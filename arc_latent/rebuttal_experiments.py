"""Experiments requested in the ICLR 2027 reviews of the grid-state handoff paper.

Subcommands (all read existing checkpoints unless noted; nothing under ``runs/stepwise_executor`` is modified):

- ``scratchpad_reeval``: re-evaluate the generic scratchpad with the step index passed on every hard-feedback
  call (the original ``evaluate`` omitted it; soft feedback was unaffected).
- ``intermediate``: per-step exact accuracy of each executor's *own* output head, under free rollout and
  under reference (teacher-forced) inputs, for grid-state re-entry and latent handoff.
- ``latent_swap``: boundary interventions on frozen latent-handoff checkpoints (keep the hidden state, replace
  it by the canonical encoding of the reference intermediate grid, or by the encoding of the model's own
  decoded grid) plus predecessor-identity decodability of the boundary state.
- ``leakage_audit``: grid-level overlap between training and evaluation splits (CPU only).
- ``make_train3``: write ``data/synthetic_concepts_v1_train3``: the original dataset unchanged plus
  three-operation training tasks whose vectors are disjoint from the Depth split and contain no held pair.
- ``report``: collect everything under ``--out-root`` into ``reports/REBUTTAL_EXPERIMENTS_ZH.md``.
"""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import stepwise_executor as se
from .data import read_json, sha256, write_json

ROOT = Path('runs/stepwise_executor')
EVAL = ('test', 'ood_pair', 'ood_depth')
LABEL = {'val': 'Val', 'test': 'Test', 'ood_param': 'Param', 'ood_pair': 'Pair', 'ood_depth': 'Depth'}


def load_data(visual, annotations_path, side=14):
    a = argparse.Namespace(visual=visual, annotations=annotations_path)
    annotations, rows, ids, parts = se.load_split_data(a)
    return annotations, se.build_steps(rows, annotations, side), parts


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {'mean': statistics.mean(values), 'sd': statistics.stdev(values) if len(values) > 1 else 0.,
            'values': values}


def batches(ids, size=256):
    for i in range(0, len(ids), size):
        yield ids[i:i + size]


def by_length(items):
    groups = defaultdict(list)
    for t, item in items.items():
        groups[len(item['steps'])].append(t)
    return groups


def step_tokens(model, step_lists, device):
    return torch.stack([model.rule_token(se.onehot_slots([sl[k] for sl in step_lists]).to(device))
                        for k in range(len(step_lists[0]))], 1)


def exact(pred, target):
    return (pred == target).flatten(1).all(1)


# ---------------------------------------------------------------- scratchpad

def run_scratchpad_reeval(a):
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    se.as_recurrent_whole(data)
    out = Path(a.out_root) / 'scratchpad_fixed'
    for seed in a.seeds:
        executors = se.load_executors(ROOT / f'scratchpad_latent_seed{seed}' / 'executor.pt', device)
        result = {}
        for split in se.EVAL_SPLITS:
            items = se.query_items(data, parts[split])
            for item in items.values():
                item.pop('inter')
            result[split] = {}
            for mode in ('soft', 'hard'):
                correct, _, _ = se.evaluate(executors, items, device, mode)
                result[split][mode] = sum(correct.values()) / len(correct)
            # predict() goes through run_chain, which always passed the index; the two must now agree.
            preds = se.predict(executors, items, device, 'hard')
            agree = sum(bool((preds[t] == items[t]['gold']).all()) for t in items) / len(items)
            result[split]['hard_via_run_chain'] = agree
        old = read_json(ROOT / f'scratchpad_latent_seed{seed}' / 'results.json')
        result['original'] = {s: {m: old[s][m]['task_exact'] for m in old[s]} for s in old}
        write_json(out / f'seed{seed}.json', result)
        print('scratchpad seed', seed, {s: result[s] for s in se.EVAL_SPLITS}, flush=True)


# ---------------------------------------------------------------- own-head intermediate accuracy

@torch.no_grad()
def grid_state_steps(executors, items, device):
    """Free hard rollout and reference-input local accuracy, per step position."""
    free, local, chain_ok = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for k, tids in by_length(items).items():
        if k < 2:
            continue
        for chunk in batches(tids):
            x = torch.stack([items[t]['x'] for t in chunk]).to(device)
            inter = [torch.stack([items[t]['inter'][s] for t in chunk]).to(device) for s in range(k + 1)]
            step_lists = [items[t]['steps'] for t in chunk]
            cur, alive = x, torch.ones(len(chunk), dtype=torch.bool, device=device)
            for s in range(k):
                steps = [sl[s] for sl in step_lists]
                cur = se.apply_step(executors, cur, steps, 'hard', device, s).argmax(1)
                hit = exact(cur, inter[s + 1])
                alive &= hit
                key = f'{k}-step, step {s + 1}'
                free[key][0] += int(hit.sum()); free[key][1] += len(chunk)
                chain_ok[key][0] += int(alive.sum()); chain_ok[key][1] += len(chunk)
                ref = se.apply_step(executors, inter[s], steps, 'hard', device, s).argmax(1)
                local[key][0] += int(exact(ref, inter[s + 1]).sum()); local[key][1] += len(chunk)
    return free, local, chain_ok


@torch.no_grad()
def latent_steps(model, items, device):
    """Own-head readout of every latent segment under free latent rollout (readouts are never fed back)."""
    free, chain_ok = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for k, tids in by_length(items).items():
        if k < 2:
            continue
        for chunk in batches(tids):
            x = torch.stack([items[t]['x'] for t in chunk]).to(device)
            inter = [torch.stack([items[t]['inter'][s] for t in chunk]).to(device) for s in range(k + 1)]
            tokens = step_tokens(model, [items[t]['steps'] for t in chunk], device)
            states = model.color(x).flatten(1, 2) + model.position()
            alive = torch.ones(len(chunk), dtype=torch.bool, device=device)
            for s in range(k):
                states = model.decoder(torch.cat([tokens[:, s:s + 1], states], 1))[:, 1:]
                pred = model.head(states).argmax(-1).reshape(-1, model.side, model.side)
                hit = exact(pred, inter[s + 1])
                alive &= hit
                key = f'{k}-step, step {s + 1}'
                free[key][0] += int(hit.sum()); free[key][1] += len(chunk)
                chain_ok[key][0] += int(alive.sum()); chain_ok[key][1] += len(chunk)
    return free, chain_ok


def rates(counter):
    return {k: c / n for k, (c, n) in sorted(counter.items())}


def run_intermediate(a):
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    out = Path(a.out_root) / 'intermediate'
    for variant in ('stepwise_final', 'segmented_latent', 'segmented_latent_aux'):
        for seed in range(5):
            path = ROOT / f'{variant}_seed{seed}' / 'executor.pt'
            if variant == 'segmented_latent_aux':
                path = Path('runs/latent_aux_20260922') / f'{variant}_seed{seed}' / 'executor.pt'
            if not path.exists():
                continue
            executors = se.load_executors(path, device)
            result = {}
            for split in EVAL:
                items = se.query_items(data, parts[split])
                if variant == 'stepwise_final':
                    free, local, chain_ok = grid_state_steps(executors, items, device)
                    result[split] = {'free_rollout': rates(free), 'reference_input': rates(local),
                                     'all_steps_correct_so_far': rates(chain_ok)}
                else:
                    free, chain_ok = latent_steps(executors[0], items, device)
                    result[split] = {'free_rollout': rates(free), 'all_steps_correct_so_far': rates(chain_ok)}
            write_json(out / f'{variant}_seed{seed}.json', result)
            print('intermediate', variant, seed, json.dumps(result)[:400], flush=True)


# ---------------------------------------------------------------- latent boundary interventions

@torch.no_grad()
def latent_with_boundary(model, x, tokens, inter, mode):
    """Run latent segments; at each non-final boundary keep, or replace, the hidden pixel state."""
    states = model.color(x).flatten(1, 2) + model.position()
    first_boundary = None
    k = tokens.shape[1]
    for s in range(k):
        states = model.decoder(torch.cat([tokens[:, s:s + 1], states], 1))[:, 1:]
        if s + 1 < k:
            if first_boundary is None:
                first_boundary = states
            if mode == 'reference_grid':
                states = model.color(inter[s + 1]).flatten(1, 2) + model.position()
            elif mode == 'own_decoded_grid':
                grid = model.head(states).argmax(-1)
                states = model.color(grid) + model.position()
    return model.head(states).argmax(-1).reshape(-1, model.side, model.side), first_boundary


def predecessor_probe(train_feats, train_labels, test_feats, test_labels, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(train_feats)
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(scaler.transform(train_feats), train_labels)
    return float(clf.score(scaler.transform(test_feats), test_labels))


@torch.no_grad()
def boundary_features(model, data, ids, device, source):
    """Mean-pooled first-boundary state of two-operation tasks, labelled by the first primitive's family.

    ``source='latent'``: the hidden state the latent executor hands to step 2. ``source='grid'``: the
    canonical input encoding of the reference intermediate grid (what grid-state re-entry hands over)."""
    feats, labels = [], []
    tids = [t for t in ids if len(data[t]['steps']) == 2]
    for chunk in batches(tids):
        for j in range(4):
            x = torch.stack([data[t]['demos'][j][0] for t in chunk]).to(device)
            mid = torch.stack([data[t]['demos'][j][1] for t in chunk]).to(device)
            if source == 'latent':
                tokens = step_tokens(model, [data[t]['steps'] for t in chunk], device)
                _, h = latent_with_boundary(model, x, tokens, None, 'keep')
            else:
                h = model.color(mid).flatten(1, 2) + model.position()
            feats.append(h.mean(1).cpu())
            labels += [se.family_index(data[t]['steps'][0]) for t in chunk]
    return torch.cat(feats).numpy(), np.array(labels)


def run_latent_swap(a):
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    out = Path(a.out_root) / 'latent_swap'
    for seed in range(5):
        model = se.load_executors(ROOT / f'segmented_latent_seed{seed}' / 'executor.pt', device)[0]
        result = {}
        for split in EVAL:
            items = se.query_items(data, parts[split])
            counts = defaultdict(lambda: [0, 0])
            for k, tids in by_length(items).items():
                if k < 2:
                    continue
                for chunk in batches(tids):
                    x = torch.stack([items[t]['x'] for t in chunk]).to(device)
                    gold = torch.stack([items[t]['gold'] for t in chunk]).to(device)
                    inter = [torch.stack([items[t]['inter'][s] for t in chunk]).to(device) for s in range(k + 1)]
                    tokens = step_tokens(model, [items[t]['steps'] for t in chunk], device)
                    for mode in ('keep', 'reference_grid', 'own_decoded_grid'):
                        pred, _ = latent_with_boundary(model, x, tokens, inter, mode)
                        counts[mode][0] += int(exact(pred, gold).sum()); counts[mode][1] += len(chunk)
            result[split] = {m: c / n for m, (c, n) in counts.items()}
        lat_tr = boundary_features(model, data, parts['train'], device, 'latent')
        lat_te = boundary_features(model, data, parts['test'], device, 'latent')
        grid_tr = boundary_features(model, data, parts['train'], device, 'grid')
        grid_te = boundary_features(model, data, parts['test'], device, 'grid')
        result['predecessor_family_probe'] = {
            'latent_boundary_state': predecessor_probe(*lat_tr, *lat_te, seed),
            'reference_grid_encoding': predecessor_probe(*grid_tr, *grid_te, seed),
            'chance_majority': float(Counter(lat_te[1]).most_common(1)[0][1] / len(lat_te[1])),
            'families': len(se.FAMILIES)}
        write_json(out / f'seed{seed}.json', result)
        print('latent_swap seed', seed, result, flush=True)


# ---------------------------------------------------------------- signature removal

@torch.no_grad()
def first_boundary_states(model, data, ids, device, source='demos'):
    """First-boundary latent states of two-operation tasks with (predecessor, successor) family labels."""
    out = []
    tids = [t for t in ids if len(data[t]['steps']) == 2]
    views = range(4) if source == 'demos' else [None]
    for chunk in batches(tids, 128):
        tokens = step_tokens(model, [data[t]['steps'] for t in chunk], device)
        for j in views:
            grids = [data[t]['demos'][j] if j is not None else data[t]['query'] for t in chunk]
            x = torch.stack([g[0] for g in grids]).to(device)
            h = model.decoder(torch.cat([tokens[:, :1], model.color(x).flatten(1, 2) + model.position()], 1))[:, 1:]
            out.append({'h': h, 'tokens': tokens, 'mid': torch.stack([g[1] for g in grids]).to(device),
                        'gold': torch.stack([g[2] for g in grids]).to(device),
                        'pred': torch.tensor([se.family_index(data[t]['steps'][0]) for t in chunk], device=device),
                        'succ': torch.tensor([se.family_index(data[t]['steps'][1]) for t in chunk], device=device)})
    return out


@torch.no_grad()
def run_signature_shift(a):
    """Remove the predecessor-specific mean of the latent boundary state and align it to the successor's
    training inputs, leaving everything else unchanged.

    For a boundary state H produced by predecessor family p and consumed by successor family s,
    ``aligned`` feeds H - mu_out[p] + mu_in[s]: mu_out[p] is the per-position mean of states produced by p
    in training, mu_in[s] the per-position mean of states s received in training. ``misaligned`` uses the
    training-input mean of a different successor instead (specificity control). Means come from training
    demonstrations only."""
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    out = Path(a.out_root) / 'signature_shift'
    families = len(se.FAMILIES)
    for seed in range(5):
        torch.manual_seed(seed)
        model = se.load_executors(ROOT / f'segmented_latent_seed{seed}' / 'executor.pt', device)[0]
        train = first_boundary_states(model, data, parts['train'], device)
        n, d = train[0]['h'].shape[1:]
        sums = {k: torch.zeros(families, n, d, device=device) for k in ('out', 'in')}
        counts = {k: torch.zeros(families, device=device) for k in ('out', 'in')}
        for b in train:
            for key, lab in (('out', b['pred']), ('in', b['succ'])):
                sums[key].index_add_(0, lab, b['h'])
                counts[key].index_add_(0, lab, torch.ones_like(lab, dtype=torch.float))
        mu = {k: sums[k] / counts[k].clamp_min(1)[:, None, None] for k in sums}
        seen_in = (counts['in'] > 0).nonzero().flatten().tolist()

        def shifted(b, mode):
            if mode == 'keep':
                return b['h']
            succ = b['succ']
            if mode == 'misaligned':
                succ = torch.tensor([random.Random(int(s) * 97 + seed).choice([c for c in seen_in if c != int(s)])
                                     for s in b['succ'].tolist()], device=device)
            return b['h'] - mu['out'][b['pred']] + mu['in'][succ]

        def probe_features(batches_, mode):
            return (torch.cat([shifted(b, mode).mean(1) for b in batches_]).cpu().numpy(),
                    torch.cat([b['pred'] for b in batches_]).cpu().numpy())

        result = {}
        for split in ('test', 'ood_pair'):
            ev = first_boundary_states(model, data, parts[split], device, source='query')
            result[split] = {}
            for mode in ('keep', 'aligned', 'misaligned'):
                final = readout = total = 0
                for b in ev:
                    h = shifted(b, mode)
                    readout += int(exact(model.head(h).argmax(-1).reshape(-1, model.side, model.side), b['mid']).sum())
                    h2 = model.decoder(torch.cat([b['tokens'][:, 1:2], h], 1))[:, 1:]
                    pred = model.head(h2).argmax(-1).reshape(-1, model.side, model.side)
                    final += int(exact(pred, b['gold']).sum())
                    total += len(pred)
                result[split][mode] = {'final': final / total, 'intermediate_readout': readout / total, 'tasks': total}
        test_ev = first_boundary_states(model, data, parts['test'], device, source='query')
        result['predecessor_probe'] = {mode: predecessor_probe(*probe_features(train, mode), *probe_features(test_ev, mode), seed)
                                       for mode in ('keep', 'aligned')}
        result['protocol'] = {'means_from': 'training demonstrations of two-operation tasks', 'per_position': True,
                              'successor_training_predecessors': {
                                  se.FAMILIES[s]: sorted({se.FAMILIES[int(p)] for b in train
                                                          for p, q in zip(b['pred'].tolist(), b['succ'].tolist()) if q == s})
                                  for s in seen_in}}
        write_json(out / f'seed{seed}.json', result)
        print('signature_shift seed', seed, {k: v for k, v in result.items() if k != 'protocol'}, flush=True)


# ---------------------------------------------------------------- what the successor reads

@torch.no_grad()
def run_boundary_components(a):
    """Decompose the latent boundary state and test which component breaks held-out pairs.

    Every two-operation query is evaluated per (predecessor, successor) pair under boundary states:

    - ``keep``: the latent state as trained.
    - ``grid``: input encoding of the model's own decoded grid (colour and fresh positions).
    - ``latent_fresh_pos``: latent state minus its fitted positional component plus fresh positions.
    - ``grid_old_pos``: own decoded grid colours plus the latent state's positional component.

    The positional component is a per-token linear regression of the latent state onto the one-hot canvas
    position, fitted on training demonstrations: H ~ C(pos) + residual. Position probes report how well each
    token's current canvas cell can be decoded from H with a linear classifier fitted on training states."""
    from sklearn.linear_model import LogisticRegression
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    out = Path(a.out_root) / 'boundary_components'
    for seed in range(5):
        model = se.load_executors(ROOT / f'segmented_latent_seed{seed}' / 'executor.pt', device)[0]
        n = model.side ** 2
        train = first_boundary_states(model, data, parts['train'], device)
        # Positional component: mean latent state at each canvas position over training states.
        pos_mean = torch.cat([b['h'] for b in train]).mean(0)                      # (n, d)
        result = {'pairs': {}}
        for split in ('test', 'ood_pair'):
            ev = first_boundary_states(model, data, parts[split], device, source='query')
            counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
            for b in ev:
                grid = model.head(b['h']).argmax(-1)
                fresh = model.color(grid) + model.position()
                variants = {'keep': b['h'], 'grid': fresh,
                            'latent_fresh_pos': b['h'] - pos_mean + model.position(),
                            'grid_old_pos': model.color(grid) + pos_mean}
                for mode, h in variants.items():
                    h2 = model.decoder(torch.cat([b['tokens'][:, 1:2], h], 1))[:, 1:]
                    ok = exact(model.head(h2).argmax(-1).reshape(-1, model.side, model.side), b['gold'])
                    for i, hit in enumerate(ok.tolist()):
                        key = f"{se.FAMILIES[int(b['pred'][i])]}->{se.FAMILIES[int(b['succ'][i])]}"
                        counts[key][mode][0] += hit
                        counts[key][mode][1] += 1
            result['pairs'][split] = {k: {m: c / t for m, (c, t) in v.items()} | {'tasks': next(iter(v.values()))[1]}
                                      for k, v in counts.items()}
        # Position probe: decode each token's canvas cell from its state (subsample tokens for speed).
        g = torch.Generator().manual_seed(seed)
        def tokens_of(batches_, per=8):
            xs, ys, fam = [], [], []
            for b in batches_:
                idx = torch.randint(0, n, (b['h'].shape[0], per), generator=g).to(device)
                xs.append(torch.gather(b['h'], 1, idx[..., None].expand(-1, -1, b['h'].shape[-1])).flatten(0, 1))
                ys.append(idx.flatten()); fam.append(b['pred'][:, None].expand(-1, per).flatten())
            return torch.cat(xs).cpu().numpy(), torch.cat(ys).cpu().numpy(), torch.cat(fam).cpu().numpy()
        xtr, ytr, _ = tokens_of(train, 4)
        clf = LogisticRegression(max_iter=300).fit(xtr[:40000], ytr[:40000])
        result['position_probe'] = {}
        for split in ('test', 'ood_pair'):
            ev = first_boundary_states(model, data, parts[split], device, source='query')
            xte, yte, fam = tokens_of(ev)
            pred = clf.predict(xte)
            result['position_probe'][split] = {se.FAMILIES[f]: float((pred[fam == f] == yte[fam == f]).mean())
                                               for f in sorted(set(fam.tolist()))}
        write_json(out / f'seed{seed}.json', result)
        print('boundary_components seed', seed, json.dumps(result['pairs']['ood_pair']), result['position_probe'], flush=True)


# ---------------------------------------------------------------- attention routing of the successor

PAD = 10


def decoder_with_attention(model, inputs):
    """Run the shared Transformer stack layer by layer, returning its output and each layer's per-head
    attention weights (batch, heads, tokens, tokens). Equivalent to ``model.decoder`` (pre-norm, no dropout)."""
    x, weights = inputs, []
    for layer in model.decoder.layers:
        h = layer.norm1(x)
        attn, w = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=False)
        x = x + attn
        x = x + layer._ff_block(layer.norm2(x))
        weights.append(w)
    if model.decoder.norm is not None:
        x = model.decoder.norm(x)
    return x, weights


def translation_sources(step, mid, side):
    """For a translate primitive applied to canvas ``mid``, map each output cell to its source cell.

    Returns (targets, sources) as flat canvas indices, restricted to cells whose source lies inside the
    grid (``prepare_concept_synthetic._geometric``: left/right/up/down by ``amount``)."""
    from .prepare_concept_synthetic import INDEX
    direction, amount = int(step[INDEX['translate_direction']]), int(step[INDEX['translate_amount']])
    rows = int((mid[:, 0] != PAD).sum()); cols = int((mid[0] != PAD).sum())
    dr, dc = {1: (0, amount), 2: (0, -amount), 3: (amount, 0), 4: (-amount, 0)}[direction]
    targets, sources = [], []
    for i in range(rows):
        for j in range(cols):
            si, sj = i + dr, j + dc
            if 0 <= si < rows and 0 <= sj < cols:
                targets.append(i * side + j); sources.append(si * side + sj)
    return targets, sources


@torch.no_grad()
def run_attention_routing(a):
    """Does a held-out predecessor's latent state misroute the successor's attention?

    For translate as the second operation, every output cell should read the cell it is copied from. We
    record the successor's attention under three conditions and measure, per layer and head, the mean
    attention weight on the correct source cell (and how often it is the argmax):

    1. seen pair, reflect -> translate, latent state (Test split);
    2. held-out pair, rotate -> translate, latent state (Pair split);
    3. held-out pair, rotate -> translate, re-encoded own decoded grid.
    Condition 4 repeats condition 1 with the re-encoded grid. The routing head is chosen on condition 3."""
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    out = Path(a.out_root) / 'attention_routing'
    fam = {f: i for i, f in enumerate(se.FAMILIES)}
    conditions = {'seen_reflect_translate_latent': ('test', 'reflect', 'latent'),
                  'seen_reflect_translate_grid': ('test', 'reflect', 'grid'),
                  'heldout_rotate_translate_latent': ('ood_pair', 'rotate', 'latent'),
                  'heldout_rotate_translate_grid': ('ood_pair', 'rotate', 'grid')}
    for seed in range(5):
        model = se.load_executors(ROOT / f'segmented_latent_seed{seed}' / 'executor.pt', device)[0]
        side = model.side
        result = {}
        for name, (split, pred_family, mode) in conditions.items():
            tids = [t for t in parts[split] if len(data[t]['steps']) == 2
                    and se.family_index(data[t]['steps'][0]) == fam[pred_family]
                    and se.family_index(data[t]['steps'][1]) == fam['translate']]
            q = torch.stack([data[t]['query'] for t in tids]).to(device)          # (B, 3, side, side)
            tokens = step_tokens(model, [data[t]['steps'] for t in tids], device)
            h1 = model.decoder(torch.cat([tokens[:, :1], model.color(q[:, 0]).flatten(1, 2) + model.position()], 1))[:, 1:]
            if mode == 'grid':
                h1 = model.color(model.head(h1).argmax(-1)) + model.position()
            inputs = torch.cat([tokens[:, 1:2], h1], 1)
            h2, weights = decoder_with_attention(model, inputs)
            # Reference: the standard (non-fused) path; dropout is 0, so train mode only disables the fused kernel.
            model.decoder.train(); reference = model.decoder(inputs); model.decoder.eval()
            assert torch.allclose(h2, reference, atol=1e-3)
            final = exact(model.head(h2[:, 1:]).argmax(-1).reshape(-1, side, side), q[:, 2])
            layers, heads = len(weights), weights[0].shape[1]
            on_source = torch.zeros(layers, heads, device=device); argmax_hit = torch.zeros(layers, heads, device=device)
            cells = 0
            for b, t in enumerate(tids):
                tg, src = translation_sources(data[t]['steps'][1], q[b, 1], side)
                tg = torch.tensor(tg, device=device) + 1; src = torch.tensor(src, device=device) + 1   # token 0 is the op
                for l, w in enumerate(weights):
                    rows = w[b][:, tg]                                                # (heads, cells, tokens)
                    on_source[l] += rows.gather(2, src[None, :, None].expand(heads, -1, 1)).squeeze(-1).sum(1)
                    argmax_hit[l] += (rows.argmax(-1) == src[None]).float().sum(1)
                cells += len(tg)
            result[name] = {'tasks': len(tids), 'final_accuracy': float(final.float().mean()), 'cells': cells,
                            'mean_weight_on_source': (on_source / cells).tolist(),
                            'argmax_is_source': (argmax_hit / cells).tolist()}
        ref = torch.tensor(result['heldout_rotate_translate_grid']['mean_weight_on_source'])
        l, h = divmod(int(ref.argmax()), ref.shape[1])
        result['routing_head'] = {'layer': l, 'head': h, 'chosen_on': 'heldout_rotate_translate_grid',
                                  **{name: {'weight_on_source': result[name]['mean_weight_on_source'][l][h],
                                            'argmax_is_source': result[name]['argmax_is_source'][l][h],
                                            'final_accuracy': result[name]['final_accuracy']}
                                     for name in conditions}}
        write_json(out / f'seed{seed}.json', result)
        print('attention_routing seed', seed, json.dumps(result['routing_head']), flush=True)


# ---------------------------------------------------------------- neighbour content in latent tokens

NEIGHBOUR_OFFSETS = [(0, 0)] + [(dr * k, dc * k) for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)) for k in (1, 2, 3)]


def neighbour_samples(features, mid, preds, offset, per_grid, generator):
    """Token features at cells (i, j) and the reference colour at (i+dr, j+dc), for cells inside the grid
    whose neighbour is inside the grid and differs in colour from the cell itself (offset (0,0): all cells)."""
    dr, dc = offset
    xs, ys, fs = [], [], []
    side = mid.shape[-1]
    mid = mid.cpu().numpy()
    for b in range(mid.shape[0]):
        rows = int((mid[b, :, 0] != PAD).sum()); cols = int((mid[b, 0] != PAD).sum())
        cells = [(i, j) for i in range(rows) for j in range(cols)
                 if 0 <= i + dr < rows and 0 <= j + dc < cols
                 and ((dr, dc) == (0, 0) or mid[b, i + dr, j + dc] != mid[b, i, j])]
        if not cells:
            continue
        pick = torch.randperm(len(cells), generator=generator)[:per_grid].tolist()
        idx = torch.tensor([cells[p][0] * side + cells[p][1] for p in pick], device=features.device)
        src = [(cells[p][0] + dr) * side + cells[p][1] + dc for p in pick]
        xs.append(features[b, idx]); ys.append(torch.as_tensor(mid[b].flatten()[src], device=features.device))
        fs.append(preds[b].expand(len(pick)))
    if not xs:
        return None
    return torch.cat(xs), torch.cat(ys), torch.cat(fs)


def fit_probe(x, y, classes=11, steps=400):
    """Multinomial logistic regression on standardized features, trained full-batch on the device."""
    mean, std = x.mean(0), x.std(0).clamp_min(1e-4)
    with torch.enable_grad():
        lin = torch.nn.Linear(x.shape[1], classes).to(x.device)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
        xn = (x - mean) / std
        for _ in range(steps):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(lin(xn), y).backward()
            opt.step()
    return lambda z: lin((z - mean) / std).argmax(-1)


@torch.no_grad()
def run_neighbour_content(a):
    """Does a latent token carry the colours of other cells, and does that layout depend on the predecessor?

    For each offset, a linear probe maps the first-boundary state of token (i, j) to the reference colour of
    cell (i+dr, j+dc). Non-zero offsets only score cells whose neighbour colour differs from their own.
    Probes are fitted on training demonstrations (all predecessors, or reflect only) and evaluated on Test
    queries by predecessor family. The control applies the same probes to the input encoding of the
    reference intermediate grid."""
    device = torch.device(a.device)
    annotations, data, parts = load_data(a.visual, a.annotations)
    out = Path(a.out_root) / 'neighbour_content'
    fam = {f: i for i, f in enumerate(se.FAMILIES)}
    for seed in range(5):
        model = se.load_executors(ROOT / f'segmented_latent_seed{seed}' / 'executor.pt', device)[0]
        gen = torch.Generator().manual_seed(seed)
        train = first_boundary_states(model, data, parts['train'], device)
        test = first_boundary_states(model, data, parts['test'], device, source='query')
        encode = lambda b: model.color(b['mid']).flatten(1, 2) + model.position()
        result = {}
        for offset in NEIGHBOUR_OFFSETS:
            key = f'{offset[0]},{offset[1]}'
            result[key] = {}
            for source in ('latent', 'grid'):
                feats = (lambda b: b['h']) if source == 'latent' else encode
                tr = [neighbour_samples(feats(b), b['mid'], b['pred'], offset, 6, gen) for b in train]
                tr = [t for t in tr if t is not None]
                x, y, f = (torch.cat([t[i] for t in tr]) for i in range(3))
                te = [neighbour_samples(feats(b), b['mid'], b['pred'], offset, 64, gen) for b in test]
                te = [t for t in te if t is not None]
                xt, yt, ft = (torch.cat([t[i] for t in te]) for i in range(3))
                probes = {'all_predecessors': fit_probe(x, y)}
                if source == 'latent':
                    keep = f == fam['reflect']
                    probes['reflect_only'] = fit_probe(x[keep], y[keep])
                entry = {}
                for name, probe in probes.items():
                    hit = probe(xt) == yt
                    entry[name] = {se.FAMILIES[g]: float(hit[ft == g].float().mean())
                                   for g in sorted(set(ft.tolist())) if (ft == g).sum() >= 50}
                entry['majority_baseline'] = float((yt == torch.mode(y).values).float().mean())
                entry['test_cells'] = int(len(yt))
                result[key][source] = entry
        write_json(out / f'seed{seed}.json', result)
        print('neighbour_content seed', seed, flush=True)


# ---------------------------------------------------------------- leakage audit

def run_leakage_audit(a):
    rows = read_json(a.visual)
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    key = lambda g: json.dumps(g, separators=(',', ':'))
    split_of = {r['task_id']: r['split'] for r in rows}
    train_inputs, train_pairs, train_vectors = set(), set(), set()
    train_states = set()
    for r in rows:
        if r['split'] != 'train':
            continue
        vec = tuple(annotations[r['task_id']]['concept_vector'])
        train_vectors.add(vec)
        for p in r['train'] + r['test']:
            train_inputs.add(key(p['input']))
            train_pairs.add(key(p['input']) + '|' + key(p['output']))
            train_states.add(key(p['input']))
            for g in se.intermediate_grids(p['input'], vec):
                train_states.add(key(g.tolist()))
    result = {}
    for split in ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth'):
        tids = [r for r in rows if r['split'] == split]
        q_in = q_pair = inter_hit = inter_total = vec_seen = 0
        for r in tids:
            vec = tuple(annotations[r['task_id']]['concept_vector'])
            vec_seen += vec in train_vectors
            q = r['test'][0]
            q_in += key(q['input']) in train_inputs
            q_pair += (key(q['input']) + '|' + key(q['output'])) in train_pairs
            mids = se.intermediate_grids(q['input'], vec)[:-1]
            inter_total += len(mids)
            inter_hit += sum(key(g.tolist()) in train_states for g in mids)
        result[split] = {'tasks': len(tids), 'program_vector_seen_in_train': vec_seen,
                         'query_input_identical_to_a_train_grid': q_in,
                         'query_input_output_pair_identical_to_train': q_pair,
                         'query_intermediate_grids': inter_total,
                         'query_intermediate_grid_identical_to_a_train_state': inter_hit}
    result['hashes'] = {p: sha256(p) for p in (a.visual, a.annotations)}
    write_json(Path(a.out_root) / 'leakage_audit.json', result)
    print(json.dumps(result, indent=1))


# ---------------------------------------------------------------- three-operation training data

def run_make_train3(a):
    from . import prepare_concept_synthetic as pcs
    rows = read_json(a.visual)
    annotations = read_json(a.annotations)
    split_of = {r['task_id']: r['split'] for r in rows}
    depth_vectors = {tuple(x['concept_vector']) for x in annotations if split_of[x['task_id']] == 'ood_depth'}
    pool = sorted(set(pcs.vector_groups()['ood_depth']) - depth_vectors)
    rng = random.Random(a.train3_seed)
    chosen = rng.sample(pool, a.train3_vectors)
    assert not any(pcs.family_pairs(v) & pcs.HELD_PAIRS for v in chosen)
    assert not set(chosen) & depth_vectors
    new_rows, new_ann = [], []
    for i, vec in enumerate(chosen):
        for _ in range(a.train3_tasks):
            pairs = pcs.make_task(vec, rng)
            tid = f'T3{rng.getrandbits(76):019x}'
            new_rows.append({'task_id': tid, 'split': 'train', 'train': pairs[:4], 'test': pairs[4:]})
            new_ann.append({'task_id': tid, 'concept_vector': list(vec), 'concepts': dict(zip(pcs.NAMES, vec)),
                            'active_operations': pcs.operations(vec), 'program': pcs.program(vec),
                            'descriptions': pcs.descriptions(vec), 'source': 'concept_synthetic_exact_generator'})
        if (i + 1) % 25 == 0:
            print('train3 vectors', i + 1, flush=True)
    out = Path(a.train3_out)
    write_json(out / 'visual.json', rows + new_rows)
    write_json(out / 'annotations.json', annotations + new_ann)
    write_json(out / 'provenance.json', {
        'base': {p: sha256(p) for p in (a.visual, a.annotations)},
        'added_train_tasks': len(new_rows), 'added_vectors': len(chosen), 'tasks_per_vector': a.train3_tasks,
        'seed': a.train3_seed, 'pool_size': len(pool),
        'rule': ('three-operation vectors from the generator ood_depth group, excluding every Depth-split '
                 'vector; none contains a held pair. All original tasks and splits are unchanged, so Pair '
                 'and Depth evaluate the same tasks; Depth is now unseen three-operation programs rather than '
                 'an unseen length.')})
    print('wrote', out, len(new_rows), 'tasks')


# ---------------------------------------------------------------- report

def pct(x):
    return '—' if x is None else f"{100 * x['mean']:.1f}±{100 * x['sd']:.1f}" if isinstance(x, dict) else f'{100 * x:.1f}'


def train_results(root, variant, seeds):
    rows = []
    for seed in seeds:
        path = Path(root) / f'{variant}_seed{seed}' / 'results.json'
        if path.exists():
            r = read_json(path)
            mode = se.MODES[variant][-1]
            rows.append({s: r[s][mode]['task_exact'] for s in r})
    return rows


def run_report(a):
    root = Path(a.out_root)
    lines = ['# Rebuttal 补充实验结果', '',
             '由 `python -m arc_latent.rebuttal_experiments report` 自动生成。均为 exact-grid accuracy (%)，mean±SD over seeds。', '']

    files = sorted((root / 'scratchpad_fixed').glob('seed*.json'))
    if files:
        rs = [read_json(f) for f in files]
        lines += ['## 1. Generic scratchpad：修复 step index 后重评（qWZw Q4）', '',
                  '| Split | soft（原） | soft（修复后） | hard（原） | hard（修复后） | hard 经 run_chain |', '|---|---:|---:|---:|---:|---:|']
        for s in se.EVAL_SPLITS:
            lines.append(f'| {LABEL[s]} | ' + ' | '.join(pct(mean_sd([r[k][m] if k != 'original' else r['original'][s][m]
                                                                       for r in rs]))
                                                       for k, m in (('original', 'soft'), (s, 'soft'), ('original', 'hard'),
                                                                    (s, 'hard'), (s, 'hard_via_run_chain'))) + ' |')
        lines += ['', f'Seeds: {len(rs)}。', '']

    inter = root / 'intermediate'
    if inter.exists():
        lines += ['## 2. 模型自身 head 的逐步中间网格准确率（qWZw Q3）', '']
        for variant, label in (('stepwise_final', 'Grid-state re-entry'), ('segmented_latent', 'Latent handoff'),
                               ('segmented_latent_aux', 'Latent + auxiliary grid loss')):
            rs = [read_json(f) for f in sorted(inter.glob(f'{variant}_seed*.json'))]
            if not rs:
                continue
            lines += [f'### {label}（{len(rs)} seeds）', '', '| Split | Step | 自由 rollout 该步正确 | 至该步全部正确 | 参考输入下局部正确 |',
                      '|---|---|---:|---:|---:|']
            for s in EVAL:
                for key in rs[0][s]['free_rollout']:
                    cells = [pct(mean_sd([r[s][field].get(key) for r in rs])) if field in rs[0][s] else '—'
                             for field in ('free_rollout', 'all_steps_correct_so_far', 'reference_input')]
                    lines.append(f'| {LABEL[s]} | {key} | ' + ' | '.join(cells) + ' |')
            lines.append('')
        lines += ['Latent 的中间读出使用模型自身输出 head 作用于该段隐状态；该读出在推理中不回注下一段。', '']

    files = sorted((root / 'latent_swap').glob('seed*.json'))
    if files:
        rs = [read_json(f) for f in files]
        lines += ['## 3. 冻结 latent checkpoint 上的边界干预（UGJY；y5Hg W1）', '',
                  '| Split | 保留 hidden state | 替换为参考中间网格的标准编码 | 替换为模型自身解码网格的编码 |', '|---|---:|---:|---:|']
        for s in EVAL:
            lines.append(f'| {LABEL[s]} | ' + ' | '.join(pct(mean_sd([r[s][m] for r in rs]))
                                                       for m in ('keep', 'reference_grid', 'own_decoded_grid')) + ' |')
        probe = [r['predecessor_family_probe'] for r in rs]
        lines += ['', '前驱操作族可解码性（mean-pooled 第一边界状态 → 第一步操作族，线性 logistic regression，train 拟合、test 评估）：', '',
                  f"- Latent 边界 hidden state：{pct(mean_sd([p['latent_boundary_state'] for p in probe]))}",
                  f"- 同一参考中间网格的标准输入编码：{pct(mean_sd([p['reference_grid_encoding'] for p in probe]))}",
                  f"- 多数类基线：{pct(mean_sd([p['chance_majority'] for p in probe]))}", '']

    files = sorted((root / 'signature_shift').glob('seed*.json'))
    if files:
        rs = [read_json(f) for f in files]
        lines += ['## 3b. 只去掉前驱签名（冻结 latent，两步任务）', '',
                  'aligned：H − μ_out[前驱] + μ_in[后继]；misaligned：对齐到另一个后继的训练输入均值。均值来自训练集 demonstrations，逐位置计算。', '',
                  '| Split | 条件 | 最终准确率 | 自身 head 读中间网格 |', '|---|---|---:|---:|']
        for sp in ('test', 'ood_pair'):
            for m in ('keep', 'aligned', 'misaligned'):
                lines.append(f'| {LABEL[sp]} | {m} | ' + pct(mean_sd([r[sp][m]["final"] for r in rs])) + ' | '
                             + pct(mean_sd([r[sp][m]["intermediate_readout"] for r in rs])) + ' |')
        lines += ['', '前驱可解码性：keep ' + pct(mean_sd([r['predecessor_probe']['keep'] for r in rs]))
                  + '，aligned ' + pct(mean_sd([r['predecessor_probe']['aligned'] for r in rs])), '']

    audit = root / 'leakage_audit.json'
    if audit.exists():
        r = read_json(audit)
        lines += ['## 4. Train / eval 网格重叠审计（y5Hg Q3）', '',
                  '| Split | 任务数 | 程序向量在 train 出现 | query 输入与 train 网格相同 | query 输入输出对与 train 相同 | query 中间网格与 train 状态相同 |',
                  '|---|---:|---:|---:|---:|---:|']
        for s in ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth'):
            v = r[s]
            lines.append(f"| {LABEL[s]} | {v['tasks']} | {v['program_vector_seen_in_train']} | "
                         f"{v['query_input_identical_to_a_train_grid']} | {v['query_input_output_pair_identical_to_train']} | "
                         f"{v['query_intermediate_grid_identical_to_a_train_state']}/{v['query_intermediate_grids']} |")
        lines.append('')

    lines += ['## 5. 新训练对照（与主表同协议：15k updates、batch 64、按 val loss 选 checkpoint）', '',
              '| 条件 | Seeds | Test | Pair | Depth |', '|---|---:|---:|---:|---:|']
    for root_dir, variant, label in (
            (ROOT, 'segmented_latent', 'Latent handoff（原）'),
            (ROOT, 'stepwise_final', 'Grid-state re-entry（原）'),
            (root / 'train', 'segmented_adapter', 'Latent + residual MLP adapter + LN + positions'),
            (root / 'train', 'segmented_cond_adapter', 'Latent + primitive-conditioned adapter'),
            (root / 'train', 'segmented_latent_ss', 'Latent + scheduled sampling（参考网格编码，p: 1→0）'),
            (ROOT, 'segmented_untied_codebook', 'Untied 11-entry codebook（原，随机初始化）'),
            (root / 'train', 'segmented_untied_codebook_init', 'Untied 11-entry codebook，同初始化')):
        rs = train_results(root_dir, variant, range(5))
        if rs:
            lines.append(f'| {label} | {len(rs)} | ' + ' | '.join(pct(mean_sd([r[s] for r in rs]))
                                                              for s in EVAL) + ' |')
    lines.append('')
    rs3 = {v: train_results(root / 'train3', v, range(5))
           for v in ('segmented_latent', 'stepwise_final', 'scratchpad_latent')}
    if any(rs3.values()):
        lines += ['## 6. 训练集加入三步程序（qWZw Q2）', '',
                  'Depth 此时为训练未见的三步程序（不再是未见长度）；Pair 留出约束不变。', '',
                  '| 条件 | Seeds | Test | Pair | Depth |', '|---|---:|---:|---:|---:|']
        for v, label in (('segmented_latent', 'Latent handoff'), ('stepwise_final', 'Grid-state re-entry'),
                         ('scratchpad_latent', 'Generic scratchpad（hard feedback，第三步 embedding 已训练）')):
            if rs3[v]:
                lines.append(f'| {label} | {len(rs3[v])} | ' + ' | '.join(pct(mean_sd([r[s] for r in rs3[v]]))
                                                                       for s in EVAL) + ' |')
        lines.append('')
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['scratchpad_reeval', 'intermediate', 'latent_swap', 'leakage_audit',
                                       'make_train3', 'signature_shift', 'boundary_components', 'attention_routing', 'neighbour_content', 'report'])
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--out-root', default='runs/rebuttal')
    p.add_argument('--report', default='reports/REBUTTAL_EXPERIMENTS_ZH.md')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--train3-out', default='data/synthetic_concepts_v1_train3')
    p.add_argument('--train3-vectors', type=int, default=200)
    p.add_argument('--train3-tasks', type=int, default=3)
    p.add_argument('--train3-seed', type=int, default=1)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'scratchpad_reeval': run_scratchpad_reeval, 'intermediate': run_intermediate, 'latent_swap': run_latent_swap,
     'leakage_audit': run_leakage_audit, 'make_train3': run_make_train3, 'signature_shift': run_signature_shift,
     'boundary_components': run_boundary_components, 'attention_routing': run_attention_routing,
     'neighbour_content': run_neighbour_content,
     'report': run_report}[args.command](args)

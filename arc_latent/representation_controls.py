"""Representation controls for the concept -> token -> executor route (v1 concept data).

Does compositional generalisation come from human semantics, from factorisation, or from
discreteness? Subcommands:

- ``executor --representation R``: train the same executor as ``concept_rule_token`` (same data,
  architecture, budget, rng order and checkpoint selection) with only the concept-encoder input
  changed:
    * ``onehot``: per-slot one-hot (the main method; rerun through this code as a consistency check);
    * ``integer_semantic``: 9 scalars, slot value / max value, keeping the human order (1,2,3 = 90/180/270 degrees,
      1/2/3 cells, colours 1-4 ...). Unlike one-hot, the model can see magnitudes;
    * ``integer_permuted``: the same scalars after a fixed random permutation of the nonzero values inside every
      slot (0 = "not applied" is kept), destroying the order/magnitude meaning;
    * ``atomic_id``: one independent id per training concept vector (+ one unknown id). OOD vectors have no id and
      are evaluated with the mean training token or the token of the Hamming-nearest training vector.
  (A permutation of one-hot codes is omitted: it only reorders first-layer columns and is equivalent by construction.)
- ``frontend``: with the frozen one-hot executor, regress one continuous 512-d embedding per slot (targets are the
  first-layer columns e_{s,v}) from text or demonstrations, sum them and pass the frozen rest of the encoder.
  Compared with per-slot discrete prediction and whole-token regression on the same executor.
- ``report``: writes the summary report.
Checkpoints are selected on validation only; query outputs are used for scoring only.
"""
import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .concept_rule_token import (SLOT_SIZES, SPLITS, DemoEncoder, check_train_coverage, execute, load_rows,
                                 onehot_slots, summarize, tensor_cache, tokens_for)
from .continuous_token_baseline import Setup
from .data import read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor
from .prepare_concept_synthetic import NAMES
from .stage_a import grid_loss

REPRESENTATIONS = ('onehot', 'integer_semantic', 'integer_permuted', 'atomic_id')
EVAL_SPLITS = ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth')
OFFSETS = tuple(int(o) for o in np.cumsum((0,) + SLOT_SIZES[:-1]))


# ---------------------------------------------------------------- representations

def slot_permutations(seed):
    """perms[s][v] = new value; 0 stays 0; nonzero values are deranged whenever a slot has >= 2 of them."""
    rng = random.Random(seed)
    perms = []
    for n in SLOT_SIZES:
        values = list(range(1, n))
        shuffled = values[:]
        while len(values) > 1 and shuffled == values:
            rng.shuffle(shuffled)
        perms.append([0] + shuffled)
    return perms


def integer_features(vectors, perms=None):
    v = torch.as_tensor(vectors, dtype=torch.long)
    if perms is not None:
        v = torch.stack([torch.tensor(perms[s])[v[:, s]] for s in range(len(SLOT_SIZES))], 1)
    return v.float() / torch.tensor([n - 1 for n in SLOT_SIZES], dtype=torch.float)


class AtomicIndex:
    def __init__(self, train_vectors):
        self.vectors = sorted({tuple(int(x) for x in v) for v in train_vectors})
        self.index = {v: i for i, v in enumerate(self.vectors)}
        self.unknown = len(self.vectors)

    def lookup(self, vec, fallback='unknown'):
        vec = tuple(int(x) for x in vec)
        if vec in self.index:
            return self.index[vec]
        if fallback == 'unknown':
            return self.unknown
        return int((np.array(self.vectors) != np.array(vec)).sum(1).argmin())

    def features(self, ids):
        return F.one_hot(torch.as_tensor(ids, dtype=torch.long), self.unknown + 1).float()


def featurize(representation, vectors, atomic=None, perms=None):
    if representation == 'onehot':
        return onehot_slots(vectors)
    if representation == 'integer_semantic':
        return integer_features(vectors)
    if representation == 'integer_permuted':
        return integer_features(vectors, perms)
    if representation == 'atomic_id':
        return atomic.features([atomic.lookup(v) for v in vectors])
    raise ValueError(representation)


# ---------------------------------------------------------------- executor controls

def run_executor(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_root) / f'{a.representation}_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    inputs = [a.visual, a.annotations]
    hashes = {p: sha256(p) for p in inputs}
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    ids = [r['task_id'] for r in rows]
    split_of = {r['task_id']: r['split'] for r in rows}
    parts = {s: [t for t in ids if split_of[t] == s] for s in SPLITS}
    vectors = {t: tuple(annotations[t]['concept_vector']) for t in ids}
    if not 0.0 <= a.single_fraction <= 1.0:
        raise ValueError('--single-fraction must lie in [0, 1]')
    single_ids = [t for t in parts['train'] if len(annotations[t]['active_operations']) == 1]
    multi_ids = [t for t in parts['train'] if len(annotations[t]['active_operations']) > 1]
    subset_rng = random.Random(a.single_subset_seed)
    kept_single = set(subset_rng.sample(single_ids, round(a.single_fraction * len(single_ids))))
    parts['train'] = [t for t in parts['train'] if t in kept_single or t in multi_ids]
    check_train_coverage({t: torch.tensor(v) for t, v in vectors.items()}, parts['train'])
    perms = slot_permutations(a.permutation_seed) if a.representation == 'integer_permuted' else None
    atomic = AtomicIndex([vectors[t] for t in parts['train']]) if a.representation == 'atomic_id' else None
    features = featurize(a.representation, [vectors[t] for t in ids], atomic, perms)
    formal = dict(zip(ids, features))
    cache = tensor_cache(rows, a.side)

    # Same loop as concept_rule_token.main step 1 (rng order, sampling, selection).
    model = RuleTokenExecutor(a.side, features.shape[1], a.dim, a.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    best, history = None, []
    val_features = torch.stack([formal[t] for t in parts['val']])
    for step in range(1, a.steps + 1):
        model.train()
        chunk = rng.choices(parts['train'], k=a.batch)
        picks = [rng.randrange(4) for _ in chunk]
        x = torch.stack([cache[t]['x'][j] for t, j in zip(chunk, picks)]).to(device)
        y = torch.stack([cache[t]['y'][j] for t, j in zip(chunk, picks)]).to(device)
        f = torch.stack([formal[t] for t in chunk]).to(device)
        loss = grid_loss(model(x, f), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            correct, val_loss = execute(model, parts['val'], cache, tokens_for(model, val_features, device), device)
            history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val_loss,
                            'val_task_exact': sum(correct) / len(correct)})
            print(a.representation, history[-1], flush=True)
            if best is None or val_loss < best[0]:
                best = (val_loss, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval().requires_grad_(False)

    def split_tokens(split_ids, variant):
        if atomic is None:
            return tokens_for(model, torch.stack([formal[t] for t in split_ids]), device)
        if variant == 'nearest':
            return tokens_for(model, atomic.features([atomic.lookup(vectors[t], 'nearest') for t in split_ids]), device)
        table = tokens_for(model, atomic.features(list(range(atomic.unknown))), device)
        mean = table.mean(0)
        return torch.stack([table[atomic.index[vectors[t]]] if vectors[t] in atomic.index else mean
                            for t in split_ids])

    variants = ['mean', 'nearest'] if atomic is not None else ['exact']
    results = {}
    for split in EVAL_SPLITS:
        sid = parts[split][:a.max_tasks_per_split] if a.max_tasks_per_split else parts[split]
        results[split] = {}
        for variant in variants:
            correct, _ = execute(model, sid, cache, split_tokens(sid, variant), device)
            results[split][variant] = summarize(correct, sid, annotations)
            if atomic is not None:
                results[split][variant]['vectors_with_training_id'] = sum(vectors[t] in atomic.index for t in sid)
        print(split, {v: results[split][v]['task_exact'] for v in variants}, flush=True)

    torch.save({'model': model.state_dict(), 'config': model.config, 'best_step': best[1],
                'representation': a.representation, 'perms': perms,
                'atomic_vectors': atomic.vectors if atomic else None}, out / 'executor.pt')
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'representation': a.representation,
        'feature_dimensions': int(features.shape[1]), 'slot_permutations': perms,
        'slot_names': list(NAMES), 'atomic_training_ids': atomic.unknown if atomic else None,
        'training_composition': {'single_fraction': a.single_fraction,
                                 'single_subset_seed': a.single_subset_seed,
                                 'single_available': len(single_ids), 'single_kept': len(kept_single),
                                 'multi_kept': len(multi_ids)},
        'best_step': best[1], 'best_val_loss': best[0], 'history': history,
        'selection': 'validation query loss (same as concept_rule_token)', 'no_task_id_at_inference': atomic is None})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'query_outputs_used_for_training': False, 'wall_seconds': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    print('Completed', a.representation, 'in', round(time.time() - started, 1), 'seconds')


# ---------------------------------------------------------------- frontend: per-slot continuous

def slot_embedding_targets(executor, vectors):
    """(n, 9, dim): first-layer columns e_{s, v_s} of the frozen one-hot concept encoder."""
    columns = executor.formal_encoder[0].weight.T
    v = torch.as_tensor(vectors, dtype=torch.long, device=columns.device)
    return columns[v + torch.tensor(OFFSETS, device=columns.device)]


def compose(executor, slots):
    return executor.formal_encoder[1:](slots.sum(1) + executor.formal_encoder[0].bias)


def snap_slots(executor, slots):
    columns = executor.formal_encoder[0].weight.T
    return torch.stack([torch.cdist(slots[:, s], columns[o:o + n]).argmin(1)
                        for s, (o, n) in enumerate(zip(OFFSETS, SLOT_SIZES))], 1)


class TextSlotMapper(nn.Module):
    def __init__(self, text_dim, dim):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(text_dim, 1024), nn.GELU(), nn.Linear(1024, len(SLOT_SIZES) * dim))

    def forward(self, x):
        return self.net(x).view(len(x), len(SLOT_SIZES), self.dim)


class SlotRegressionEncoder(DemoEncoder):
    """DemoEncoder trunk with one continuous regression output per concept slot."""

    def __init__(self, side, dim, pair_layers, task_layers, token_dim):
        super().__init__(side, dim, pair_layers, task_layers, token_dim)
        self.token_dim = token_dim
        self.slot_regression = nn.Linear(dim, len(SLOT_SIZES) * token_dim)

    def forward(self, xs, ys):
        b, k = xs.shape[:2]
        position = self.position()

        def embed(grids, role):
            return self.color(grids.flatten(0, 1)).flatten(1, 2) + position + self.role.weight[role]

        seq = torch.cat([self.pair_cls.expand(b * k, -1, -1), embed(xs, 0), embed(ys, 1)], 1)
        pairs = self.pair(seq)[:, 0].view(b, k, -1)
        task = self.task(torch.cat([self.task_cls.expand(b, -1, -1), pairs], 1))[:, 0]
        return self.slot_regression(task).view(b, len(SLOT_SIZES), self.token_dim)


@torch.no_grad()
def predict_slot_embeddings(kind, net, s, ids, source, device, batch=128):
    net.eval()
    outs = []
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        if kind == 'text':
            outs.append(net(torch.stack([s.text[source][t] for t in chunk]).to(device)))
        else:
            outs.append(net(torch.stack([s.cache[t]['x'] for t in chunk]).long().to(device),
                            torch.stack([s.cache[t]['y'] for t in chunk]).long().to(device)))
    return torch.cat(outs)


def slot_loss(pred, target):
    return F.mse_loss(pred, target) + 1 - F.cosine_similarity(pred, target, dim=-1).mean()


def train_slot_frontend(kind, s, a, device, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if kind == 'text':
        net = TextSlotMapper(s.text_dim, s.dim).to(device)
        steps, batch, lr, every, pool = a.text_steps, a.text_batch, a.text_lr, a.text_eval_every, s.parts['train']
    else:
        net = SlotRegressionEncoder(s.side, a.visual_dim, a.visual_pair_layers, a.visual_task_layers, s.dim).to(device)
        steps, batch, lr, every = a.visual_steps, a.visual_batch, a.visual_lr, a.visual_eval_every
        pool = s.parts['train'] + s.extra_ids
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
    best, history = None, []
    val_ids = s.parts['val']
    for step in range(1, steps + 1):
        net.train()
        chunk = rng.choices(pool, k=batch)
        if kind == 'text':
            pred = net(torch.stack([s.text['first'][t] for t in chunk]).to(device))
        else:
            orders = [rng.sample(range(4), 4) for _ in chunk]
            pred = net(torch.stack([s.cache[t]['x'][o] for t, o in zip(chunk, orders)]).long().to(device),
                       torch.stack([s.cache[t]['y'][o] for t, o in zip(chunk, orders)]).long().to(device))
        with torch.no_grad():
            target = slot_embedding_targets(s.executor, [s.vectors[t] for t in chunk])
        loss = slot_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step % every == 0 or step == steps:
            source = 'paraphrase' if kind == 'text' else 'demos'
            with torch.no_grad():
                tokens = compose(s.executor, predict_slot_embeddings(kind, net, s, val_ids, source, device))
            correct, query_loss = execute(s.executor, val_ids, s.cache, tokens, device)
            score = (sum(correct) / len(correct), -query_loss)
            history.append({'step': step, 'train_loss': loss.item(), 'val_task_exact': score[0],
                            'val_query_loss': query_loss})
            print(f'frontend {kind}', history[-1], flush=True)
            if best is None or score > best[0]:
                best = (score, step, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[2])
    net.eval().requires_grad_(False)
    return net, {'best_step': best[1], 'best_val_task_exact': best[0][0], 'history': history,
                 'parameters': sum(p.numel() for p in net.parameters())}


def run_frontend(a):
    started = time.time()
    device = torch.device(a.device)
    out = Path(a.out_root) / f'frontend_slot_continuous_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    s = Setup(a, device)
    results, selections = {}, {}
    with torch.no_grad():
        sample = [s.vectors[t] for t in s.parts['val'][:64]]
        consistency = float((compose(s.executor, slot_embedding_targets(s.executor, sample))
                             - s.executor.rule_token(onehot_slots(sample).to(device))).abs().max())
    for k, kind in enumerate(a.kinds):
        net, selection = train_slot_frontend(kind, s, a, device, a.seed * 100 + 50 + k)
        selections[kind] = selection
        torch.save({'model': net.state_dict(), 'selection': selection}, out / f'{kind}_slot_continuous.pt')
        for source in (('first', 'paraphrase') if kind == 'text' else ('demos',)):
            for split in EVAL_SPLITS:
                ids = s.parts[split][:a.max_tasks_per_split] if a.max_tasks_per_split else s.parts[split]
                with torch.no_grad():
                    pred = predict_slot_embeddings(kind, net, s, ids, source, device)
                    raw_tokens = compose(s.executor, pred)
                    snapped = snap_slots(s.executor, pred)
                    snapped_tokens = tokens_for(s.executor, onehot_slots(snapped.cpu()), device)
                gold_vectors = torch.tensor([s.vectors[t] for t in ids], device=snapped.device)
                gold_tokens = torch.stack([s.gold[t] for t in ids])
                raw_correct, _ = execute(s.executor, ids, s.cache, raw_tokens, device)
                snap_correct, _ = execute(s.executor, ids, s.cache, snapped_tokens, device)
                entry = summarize(raw_correct, ids, s.annotations)
                entry.update(snapped_task_exact=sum(snap_correct) / len(snap_correct),
                             snapped_vector_exact=float((snapped == gold_vectors).all(1).float().mean()),
                             snapped_slot_accuracy=float((snapped == gold_vectors).float().mean()),
                             token_cosine=float(F.cosine_similarity(raw_tokens, gold_tokens).mean()))
                results[f'{kind}:slot_continuous:{source}|{split}'] = entry
        del net
        torch.cuda.empty_cache()
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {'args': vars(a), 'hashes': s.hashes, 'selections': selections,
                                       'compose_vs_rule_token_max_abs_diff': consistency,
                                       'loss': 'MSE + (1 - cosine) per slot embedding',
                                       'selection': 'validation execution accuracy of composed tokens, then query loss'})
    write_json(out / 'audit.json', {'input_hashes_unchanged': s.hashes == {p: sha256(p) for p in s.hashes},
                                    'executor_frozen': True, 'wall_seconds': time.time() - started})
    assert s.hashes == {p: sha256(p) for p in s.hashes}
    print('Completed slot-continuous frontends in', round(time.time() - started, 1), 'seconds')


# ---------------------------------------------------------------- report

def run_report(a):
    root = Path(a.out_root)
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    pct = lambda e: f"{e['task_exact']:.1%}" if e else '—'
    lines = ['# Representation controls：泛化来自语义、分解，还是离散？', '',
             f'v1 可组合 concept 数据，seed {a.seed}（单 seed，只作趋势参考）。执行器、数据、训练预算与选择规则与主方法相同，只改变 concept 编码器的输入。',
             '', '## 1. 执行器端：只换 concept 的表示', '',
             '| 表示 | 输入维度 | ' + ' | '.join(splits) + ' |', '|---|---:|' + '---:|' * len(splits)]
    labels = {'onehot': '逐槽 one-hot（主方法，同代码重跑）', 'integer_semantic': '逐槽整数，保留真实含义顺序',
              'integer_permuted': '逐槽整数，槽内打乱编号', 'atomic_id': '原子 ID'}
    for rep in REPRESENTATIONS:
        run = root / f'{rep}_seed{a.seed}'
        if not (run / 'results.json').exists():
            continue
        results, protocol = read_json(run / 'results.json'), read_json(run / 'protocol.json')
        for variant in results['test']:
            name = labels[rep] + {'exact': '', 'mean': '：OOD 用训练 token 均值', 'nearest': '：OOD 用 Hamming 最近已见规则'}[variant]
            lines.append(f"| {name} | {protocol['feature_dimensions']} | " +
                         ' | '.join(pct(results[sp].get(variant)) for sp in splits) + ' |')
        if rep == 'integer_permuted':
            perm_text = '；'.join(f'{n}: {p}' for n, p in zip(NAMES, protocol['slot_permutations']) if len(p) > 2)
    original = read_json(Path(a.source_run) / 'results.json')
    lines += ['', f"参照：原 run（`{a.source_run}`）精确 concept：" +
              '、'.join(f"{sp} {original[sp]['formal']['task_exact']:.1%}" for sp in splits) + '。']
    if 'perm_text' in locals():
        lines += ['', f'槽内排列（值 v → 新值 perm[v]）：{perm_text}。']
    lines += ['', '按操作（含该操作的题）看 ood_param：', '', '| 表示 | ' + ' | '.join(('translate', 'recolor_exact')) + ' |',
              '|---|---:|---:|']
    for rep in REPRESENTATIONS:
        run = root / f'{rep}_seed{a.seed}'
        if (run / 'results.json').exists():
            results = read_json(run / 'results.json')
            variant = next(iter(results['ood_param']))
            ops = results['ood_param'][variant]['by_operation']
            lines.append(f'| {labels[rep]} | ' + ' | '.join(
                f"{ops[o]['correct']}/{ops[o]['tasks']}" if o in ops else '—' for o in ('translate', 'recolor_exact')) + ' |')

    frontend = root / f'frontend_slot_continuous_seed{a.seed}' / 'results.json'
    lines += ['', '## 2. 入口端：逐槽连续 vs 逐槽离散 vs 整体连续（同一冻结 one-hot 执行器）', '',
              '| 入口 | ' + ' | '.join(splits) + ' |', '|---|' + '---:|' * len(splits)]
    ours = {r['task_id']: r['correct'] for r in read_json(Path(a.source_run) / 'per_task.json')}
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    split_ids = {sp: [t for t, r in ((r['task_id'], r) for r in read_json(a.visual)) if r['split'] == sp] for sp in splits}
    for label, key in (('文本：逐槽离散（逻辑回归）', 'text_concept_first'), ('文本：整体连续 token（MSE）', 'text_regression_first'),
                       ('视觉：逐槽离散（分类）', 'visual_concept'), ('视觉：整体连续 token（MSE+执行）', 'visual_token')):
        lines.append(f'| {label} | ' + ' | '.join(
            pct(summarize([ours[t][key] for t in split_ids[sp]], split_ids[sp], annotations)) for sp in splits) + ' |')
    continuous = Path(a.continuous_run) / 'results.json'
    if continuous.exists():
        c = read_json(continuous)
        for label, key in (('文本：整体连续 token（Cosine）', 'text:cosine:first'), ('文本：整体连续 token（InfoNCE 吸附）', 'text:infonce:first'),
                           ('视觉：整体连续 token（Cosine）', 'visual:cosine:demos'), ('视觉：整体连续 token（InfoNCE 吸附）', 'visual:infonce:demos')):
            lines.append(f'| {label} | ' + ' | '.join(pct(c.get(f'{key}|{sp}')) for sp in splits) + ' |')
    if frontend.exists():
        f = read_json(frontend)
        for label, key in (('文本：逐槽连续（第一描述）', 'text:slot_continuous:first'), ('视觉：逐槽连续', 'visual:slot_continuous:demos')):
            if f'{key}|test' in f:
                lines.append(f'| **{label}** | ' + ' | '.join(pct(f[f'{key}|{sp}']) for sp in splits) + ' |')
                lines.append(f'| {label}，逐槽吸附到最近 embedding | ' + ' | '.join(
                    f"{f[f'{key}|{sp}']['snapped_task_exact']:.1%}" for sp in splits) + ' |')
    lines += ['', '## 3. 判定规则（运行前写定）', '',
              '- integer_semantic ≈ integer_permuted：编号本身的含义不是泛化来源，不主张“人类语义导致泛化”。',
              '- integer_semantic 明显更好（尤其 ood_param 平移）：有序数值含义有额外作用。',
              '- atomic_id 在 test 接近 one-hot 而 OOD 塌掉：只记任务身份无法构造未见函数。',
              '- 逐槽连续 ≈ 逐槽离散，且都远高于整体连续：关键是分解而非离散；逐槽连续也失败则离散本身有作用。',
              '- 槽内打乱 one-hot 编号未跑：它只重排第一层线性层的列，与主方法数学等价。', '',
              '## 复现', '', '```powershell']
    lines += [f'.venv/Scripts/python.exe -m arc_latent.representation_controls executor --representation {r} --seed {a.seed}'
              for r in REPRESENTATIONS]
    lines += [f'.venv/Scripts/python.exe -m arc_latent.representation_controls frontend --seed {a.seed}',
              f'.venv/Scripts/python.exe -m arc_latent.representation_controls report --seed {a.seed}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['executor', 'frontend', 'report'])
    p.add_argument('--representation', choices=REPRESENTATIONS, default='onehot')
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--source-run', default='runs/concept_rule_token_512_l4_extra20k')
    p.add_argument('--continuous-run', default='runs/continuous_token_baseline_512')
    p.add_argument('--out-root', default='runs/representation_controls')
    p.add_argument('--report', default='reports/REPRESENTATION_CONTROLS_ZH.md')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--permutation-seed', type=int, default=12345)
    p.add_argument('--max-tasks-per-split', type=int, default=0)
    p.add_argument('--single-fraction', type=float, default=1.0,
                   help='Fraction of single-operation training tasks to retain; all multi-operation tasks remain.')
    p.add_argument('--single-subset-seed', type=int, default=20260919,
                   help='Fixed subset seed so executor seeds share the same retained single-operation tasks.')
    p.add_argument('--kinds', nargs='+', default=['text', 'visual'])
    p.add_argument('--text-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--text-steps', type=int, default=3000)
    p.add_argument('--text-batch', type=int, default=256)
    p.add_argument('--text-lr', type=float, default=1e-3)
    p.add_argument('--text-eval-every', type=int, default=100)
    p.add_argument('--visual-dim', type=int, default=256)
    p.add_argument('--visual-pair-layers', type=int, default=3)
    p.add_argument('--visual-task-layers', type=int, default=2)
    p.add_argument('--visual-steps', type=int, default=10000)
    p.add_argument('--visual-batch', type=int, default=32)
    p.add_argument('--visual-lr', type=float, default=3e-4)
    p.add_argument('--visual-eval-every', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'executor': run_executor, 'frontend': run_frontend, 'report': run_report}[args.command](args)

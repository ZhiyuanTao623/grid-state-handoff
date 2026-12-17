"""ExeDec-style learned decomposition: the model predicts the next primitive instead of being told it.

At every step a decomposer reads the four demonstrations and the *current* grid and predicts either the next
primitive or a stop symbol. The predicted primitive is executed by the frozen shared stepwise executor, the
new grid is read back, and the loop repeats. Nothing but the train split supervises the decomposer, and the
executor is never retrained, so the comparison against the oracle decomposition isolates two error sources:

- decomposition error: the predicted primitive sequence differs from the gold program;
- execution composition error: the executor fails even on the gold program (the oracle rollout).

The primitive vocabulary is the set of single-operation vectors that occur in train decompositions, plus a
stop symbol. Training is teacher-forced on gold intermediate grids; evaluation is a free rollout on the query.
"""
import argparse
import copy
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .concept_rule_token import SPLITS, DemoEncoder, load_rows, summarize
from .concept_schemas import V1Schema
from .data import canvas, read_json, sha256, write_json
from .mlc_baseline import DEMOS, load_extra_tasks
from .prepare_concept_synthetic import EmptyCropError
from .stepwise_executor import apply_step, build_steps, load_executors
from .visual import stack

SCHEMA = V1Schema()
STOP = 0
MAX_STEPS = 3


class StepDecomposer(nn.Module):
    """(demonstrations, current grid) -> next primitive, or stop."""

    def __init__(self, vocabulary, side=14, dim=256, pair_layers=3, task_layers=2, state_layers=2,
                 token_dim=512):
        super().__init__()
        self.config = {'vocabulary': vocabulary, 'side': side, 'dim': dim, 'pair_layers': pair_layers,
                       'task_layers': task_layers, 'state_layers': state_layers, 'token_dim': token_dim}
        self.side = side
        self.demos = DemoEncoder(side, dim, pair_layers, task_layers, token_dim)
        self.color = nn.Embedding(11, dim)
        self.row = nn.Embedding(side, dim // 2)
        self.col = nn.Embedding(side, dim // 2)
        self.state_cls = nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.state = stack(dim, state_layers)
        self.head = nn.Sequential(nn.Linear(token_dim + dim, token_dim), nn.GELU(),
                                  nn.LayerNorm(token_dim), nn.Linear(token_dim, vocabulary))

    def position(self):
        r = self.row.weight[:, None].expand(-1, self.side, -1)
        c = self.col.weight[None].expand(self.side, -1, -1)
        return torch.cat([r, c], -1).flatten(0, 1)[None]

    def forward(self, xs, ys, state):
        task, _ = self.demos(xs, ys)
        cells = self.color(state).flatten(1, 2) + self.position()
        summary = self.state(torch.cat([self.state_cls.expand(len(state), -1, -1), cells], 1))[:, 0]
        return self.head(torch.cat([task, summary], -1))


def primitive_vocabulary(annotations, train_ids):
    """Stop symbol first, then every single-operation vector occurring in train decompositions."""
    steps = {step for t in train_ids for step in SCHEMA.decompose(annotations[t]['concept_vector'])}
    return [None] + sorted(steps)


def chain_grids(grid, steps, side):
    """Canvases for the input and every intermediate state, or None when the program is undefined."""
    x = grid
    grids = [canvas(x, side)]
    for step in steps:
        try:
            x = SCHEMA.apply_step(x, step).tolist()
        except EmptyCropError:
            return None
        grids.append(canvas(x, side))
    return grids


def task_examples(rows, annotations, side):
    """Per task: demonstration tensors and, for one held-out demonstration, its gold chain and steps."""
    examples = []
    for row in rows:
        vector = tuple(annotations[row['task_id']]['concept_vector'])
        steps = SCHEMA.decompose(vector)
        chains = [chain_grids(pair['input'], steps, side) for pair in row['train']]
        if any(chain is None for chain in chains):
            continue
        examples.append({'task_id': row['task_id'], 'steps': steps, 'chains': chains,
                         'x': torch.stack([canvas(p['input'], side) for p in row['train']]),
                         'y': torch.stack([canvas(p['output'], side) for p in row['train']])})
    return examples


def extra_examples(extra, side, limit=None):
    """The cached train-vector tasks, decomposed the same way."""
    if not extra:
        return []
    count = len(extra['x']) if limit is None else min(limit, len(extra['x']))
    examples = []
    for i in range(count):
        steps = SCHEMA.decompose(tuple(extra['vectors'][i].tolist()))
        if not steps:
            continue
        grids = extra['x'][i].long()
        chains = [chain_grids(trim(grid), steps, side) for grid in grids]
        if any(chain is None for chain in chains):
            continue
        examples.append({'task_id': f'extra{i:06d}', 'steps': steps, 'chains': chains,
                         'x': grids, 'y': extra['y'][i].long()})
    return examples


def trim(grid):
    """Canvas tensor -> the stored grid (padding removed)."""
    keep = grid != 10
    return grid[:int(keep.any(1).sum()), :int(keep.any(0).sum())].tolist()


def teacher_forced_batch(examples, index, vocabulary, rng, device):
    """One (demonstrations, gold intermediate) -> next primitive sample per task in the batch."""
    xs, ys, states, targets = [], [], [], []
    for i in index:
        item = examples[i]
        query = rng.randrange(DEMOS)
        support = [j for j in range(DEMOS) if j != query][:DEMOS - 1]
        step = rng.randrange(len(item['steps']) + 1)
        xs.append(item['x'][support])
        ys.append(item['y'][support])
        states.append(item['chains'][query][step])
        targets.append(STOP if step == len(item['steps']) else vocabulary.index(item['steps'][step]))
    return (torch.stack(xs).to(device), torch.stack(ys).to(device), torch.stack(states).to(device),
            torch.tensor(targets, device=device))


@torch.no_grad()
def rollout(decomposer, executor, rows, data, vocabulary, device, oracle=False,
            max_steps=MAX_STEPS, batch=64):
    """Predict a primitive, execute it with the frozen executor, read the new grid back, repeat."""
    results = {}
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        xs = torch.stack([torch.stack([canvas(p['input'], executor[0].side) for p in r['train']])
                          for r in chunk]).to(device)
        ys = torch.stack([torch.stack([canvas(p['output'], executor[0].side) for p in r['train']])
                          for r in chunk]).to(device)
        state = torch.stack([data[r['task_id']]['query'][0] for r in chunk]).to(device)
        gold_steps = [data[r['task_id']]['steps'] for r in chunk]
        running = [True] * len(chunk)
        predicted = [[] for _ in chunk]
        for step in range(max_steps):
            if oracle:
                # The oracle executes the gold primitive even when the train vocabulary cannot name it.
                choice = [g[step] if step < len(g) else None for g in gold_steps]
            else:
                labels = decomposer(xs, ys, state).argmax(-1).tolist()
                choice = [vocabulary[label] for label in labels]
            index = [i for i, step_vector in enumerate(choice) if running[i] and step_vector is not None]
            running = [i in set(index) for i in range(len(chunk))]
            if not index:
                break
            steps = [choice[i] for i in index]
            for i, step_vector in zip(index, steps):
                predicted[i].append(step_vector)
            rows_index = torch.tensor(index, device=device)
            logits = apply_step(executor, state[rows_index], steps, 'hard', device)
            state = state.clone()
            state[rows_index] = logits.argmax(1)
        for i, row in enumerate(chunk):
            tid = row['task_id']
            results[tid] = {'task_exact': bool(torch.equal(state[i].cpu(), data[tid]['query'][-1])),
                            'decomposition_exact': predicted[i] == list(data[tid]['steps']),
                            'predicted_steps': len(predicted[i]), 'gold_steps': len(data[tid]['steps'])}
    return results


def run_train(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_root) / f'decomposer_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    inputs = [a.visual, a.annotations]
    hashes = {p: sha256(p) for p in inputs}
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    parts = {s: [r for r in rows if r['split'] == s] for s in SPLITS}
    vocabulary = primitive_vocabulary(annotations, [r['task_id'] for r in parts['train']])
    train = task_examples(parts['train'], annotations, a.side)
    train += extra_examples(load_extra_tasks(a.extra_tasks), a.side, a.extra_limit)
    val = task_examples(parts['val'], annotations, a.side)
    print('vocabulary', len(vocabulary), 'train examples', len(train), flush=True)

    decomposer = StepDecomposer(len(vocabulary), a.side, a.dim).to(device)
    opt = torch.optim.AdamW(decomposer.parameters(), lr=a.lr, weight_decay=.01)
    best, history = None, []
    val_index = list(range(len(val)))
    for step in range(1, a.steps + 1):
        decomposer.train()
        index = [rng.randrange(len(train)) for _ in range(a.batch)]
        xs, ys, states, targets = teacher_forced_batch(train, index, vocabulary, rng, device)
        loss = F.cross_entropy(decomposer(xs, ys, states), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decomposer.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            decomposer.eval()
            with torch.no_grad():
                pieces = [teacher_forced_batch(val, val_index[i:i + 128], vocabulary,
                                               random.Random(0), device) for i in range(0, len(val), 128)]
                val_loss = sum(F.cross_entropy(decomposer(*p[:3]), p[3]).item() * len(p[3])
                               for p in pieces) / max(len(val), 1)
            history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val_loss})
            print(history[-1], flush=True)
            if best is None or val_loss < best[0]:
                best = (val_loss, step, copy.deepcopy(decomposer.state_dict()))
    decomposer.load_state_dict(best[2])
    decomposer.eval().requires_grad_(False)

    executor = load_executors(Path(a.executor), device)
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    data = build_steps([r for s in splits for r in parts[s]], annotations, a.side)
    results = {}
    for split in splits:
        ids = [r['task_id'] for r in parts[split]]
        learned = rollout(decomposer, executor, parts[split], data, vocabulary, device)
        oracle = rollout(decomposer, executor, parts[split], data, vocabulary, device, oracle=True)
        results[split] = {
            'learned_decomposition': summarize([learned[t]['task_exact'] for t in ids], ids, annotations),
            'oracle_decomposition': summarize([oracle[t]['task_exact'] for t in ids], ids, annotations),
            'decomposition_exact': sum(learned[t]['decomposition_exact'] for t in ids) / max(len(ids), 1),
            'gold_program_in_train_vocabulary': sum(
                all(step in vocabulary for step in data[t]['steps']) for t in ids) / max(len(ids), 1),
            'predicted_step_counts': dict(Counter(learned[t]['predicted_steps'] for t in ids)),
            'gold_step_counts': dict(Counter(learned[t]['gold_steps'] for t in ids))}
        print(split, {'learned': round(results[split]['learned_decomposition']['task_exact'], 3),
                      'oracle': round(results[split]['oracle_decomposition']['task_exact'], 3),
                      'decomposition': round(results[split]['decomposition_exact'], 3)}, flush=True)

    torch.save({'model': decomposer.state_dict(), 'config': decomposer.config,
                'vocabulary': [list(v) if v else None for v in vocabulary], 'best_step': best[1]},
               out / 'decomposer.pt')
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'best_step': best[1], 'best_val_loss': best[0], 'history': history,
        'vocabulary': [list(v) if v else 'stop' for v in vocabulary], 'train_examples': len(train),
        'parameters': sum(p.numel() for p in decomposer.parameters()), 'executor': a.executor,
        'executor_frozen': True, 'supervision': 'gold decompositions and intermediate grids of train tasks',
        'selection': 'validation next-primitive cross entropy'})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'query_outputs_used_for_training': False,
                                    'wall_seconds': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    print('Completed decomposer in', round(time.time() - started, 1), 'seconds')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--extra-tasks', default='runs/concept_rule_token_512_l4_extra20k/extra_visual_train.pt')
    p.add_argument('--extra-limit', type=int, default=5000)
    p.add_argument('--executor', default='runs/stepwise_executor/stepwise_final_seed0/executor.pt')
    p.add_argument('--out-root', default='runs/learned_decomposition')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--dim', type=int, default=256)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    run_train(parser().parse_args())

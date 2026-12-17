"""Stage 1 for the v2 object domain: every single primitive must be learned before composition is tested.

The first v2 executors failed on single steps (object step 51%, grid transform 67%), so their composition
results were uninterpretable. Two causes are fixable without touching the evaluation data:

- class imbalance: the train split has ~1000 colour-selector vectors but ~100 per relational selector, and
  only 18-60 vectors for the rarest actions;
- too few examples: 2 tasks per vector.

An executor that is *given* the primitive does not need tasks whose demonstrations identify a rule; it only
needs (input grid, primitive, output grid) triples. This module samples such triples directly and balances
them over primitive *cells* - (selector, action) for object steps and each grid transform - so rare cells are
as frequent as common ones.

The primitive set is exactly the set of steps that occur when the train split is decomposed. Held-out moves
and the four held selector x action pairs therefore never appear; those are reported separately later as
primitive-level (not compositional) generalisation. Training, selection and the per-cell report use freshly
sampled grids only; no evaluation task of ``data/synthetic_objects_v1`` is read.
"""
import argparse
import copy
import multiprocessing
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import prepare_object_concepts as objects
from .concept_schemas import V2Schema
from .data import canvas, read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor
from .stage_a import grid_loss
from .training_checkpoint import load_resume, save_resume

SCHEMA = V2Schema()
SIDE = 22
GENERIC = (1, 0, 1, 0, 0, 0, 0)  # any object vector: only used to draw an object grid for a transform


def training_primitives(annotations_path):
    """Distinct primitive steps of every train-split task, in a stable order."""
    visual_path = Path(annotations_path).with_name('visual.json')
    split = {r['task_id']: r['split'] for r in read_json(visual_path)}
    steps = set()
    for a in read_json(annotations_path):
        if split[a['task_id']] == 'train':
            steps.update(SCHEMA.decompose(a['concept_vector']))
    return sorted(steps)


def cell(step):
    """The balancing unit: (selector, action) for an object step, the transform name for a grid transform."""
    if SCHEMA.is_transform_step(step):
        return f'transform:{objects.TRANSFORMS[step[6] - 1]}'
    return f"object:{objects.value(step, 'selector')}+{objects.value(step, 'action')}"


def sample_transition(step, rng, attempts=60):
    """One (input, output) pair where the primitive is defined and changes the grid, or None."""
    for _ in range(attempts):
        if SCHEMA.is_transform_step(step):
            grid = objects.random_grid(GENERIC, rng)
        else:
            grid = objects.random_grid(step, rng)
            if step[0] in (1, 2) and not objects.unique_extreme(grid, step[0]):
                continue
        try:
            out = SCHEMA.apply_step(grid, step)
        except objects.InvalidApplication:
            continue
        if out.shape == grid.shape and np.array_equal(out, grid):
            continue
        if max(out.shape) > SIDE:
            continue
        return grid, out
    return None


def _job(job):
    step, seed = job
    return sample_transition(step, random.Random(seed))


def build_transitions(primitives, count, seed, workers=8):
    """``count`` transitions, cells chosen uniformly, then a primitive uniformly within the cell."""
    rng = random.Random(seed)
    by_cell = defaultdict(list)
    for step in primitives:
        by_cell[cell(step)].append(step)
    cells = sorted(by_cell)
    jobs = [(rng.choice(by_cell[rng.choice(cells)]), rng.getrandbits(64)) for _ in range(count)]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            pairs = pool.map(_job, jobs, chunksize=64)
    else:
        pairs = [_job(j) for j in jobs]
    index = {step: i for i, step in enumerate(primitives)}
    kept = [(index[step], x, y) for (step, _), pair in zip(jobs, pairs) if pair for x, y in [pair]]
    return {'step': torch.tensor([k for k, _, _ in kept]),
            'x': torch.stack([canvas(x.tolist(), SIDE) for _, x, _ in kept]).to(torch.uint8),
            'y': torch.stack([canvas(y.tolist(), SIDE) for _, _, y in kept]).to(torch.uint8),
            'dropped': count - len(kept)}


def load_or_build(path, primitives, count, seed, workers):
    path = Path(path)
    if path.exists():
        cached = torch.load(path, map_location='cpu', weights_only=False)
        if cached['primitives'] == [list(p) for p in primitives] and cached['seed'] == seed:
            return cached
    data = build_transitions(primitives, count, seed, workers)
    data.update(primitives=[list(p) for p in primitives], seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data


def without_actions(data, primitives, actions):
    """Drop transitions whose primitive is one of ``actions`` (object action names); indices stay valid."""
    if not actions:
        return data
    names = objects.CONCEPTS[objects.INDEX['action']][1]
    keep = torch.tensor([not SCHEMA.is_transform_step(tuple(primitives[s])) and names[primitives[s][2]] in actions
                         for s in data['step'].tolist()]).logical_not()
    return {**data, 'step': data['step'][keep], 'x': data['x'][keep], 'y': data['y'][keep],
            'excluded': int((~keep).sum())}


@torch.no_grad()
def cell_accuracy(executor, data, primitives, device, batch=256):
    """Exact-grid accuracy per primitive cell (and overall)."""
    executor.eval()
    hits, totals = Counter(), Counter()
    onehot = SCHEMA.onehot(primitives).to(device)
    for start in range(0, len(data['step']), batch):
        step = data['step'][start:start + batch].to(device)
        x = data['x'][start:start + batch].long().to(device)
        y = data['y'][start:start + batch].long().to(device)
        pred = executor.execute(x, executor.rule_token(onehot[step])).argmax(1)
        ok = (pred == y).flatten(1).all(1).cpu().tolist()
        for s, good in zip(data['step'][start:start + batch].tolist(), ok):
            name = cell(tuple(primitives[s]))
            hits[name] += int(good)
            totals[name] += 1
    per_cell = {name: {'correct': hits[name], 'total': totals[name], 'exact': hits[name] / totals[name]}
                for name in sorted(totals)}
    overall = sum(hits.values()) / max(sum(totals.values()), 1)
    return {'overall': overall, 'cells': per_cell,
            'worst_cell': min(per_cell.items(), key=lambda kv: kv[1]['exact'])[0] if per_cell else None}


@torch.no_grad()
def validation_loss(executor, data, primitives, device, batch=256):
    executor.eval()
    onehot = SCHEMA.onehot(primitives).to(device)
    total = 0.
    for start in range(0, len(data['step']), batch):
        step = data['step'][start:start + batch].to(device)
        x = data['x'][start:start + batch].long().to(device)
        y = data['y'][start:start + batch].long().to(device)
        total += grid_loss(executor.execute(x, executor.rule_token(onehot[step])), y).item() * len(step)
    return total / len(data['step'])


def run_train(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_root) / f'primitive_L{a.layers}{a.tag}_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    hashes = {a.annotations: sha256(a.annotations)}
    primitives = training_primitives(a.annotations)
    cache = Path(a.cache_dir)
    train = load_or_build(cache / f'train_{a.train_transitions}_s{a.data_seed}.pt', primitives,
                          a.train_transitions, a.data_seed, a.workers)
    val = load_or_build(cache / f'val_{a.eval_transitions}_s{a.data_seed + 1}.pt', primitives,
                        a.eval_transitions, a.data_seed + 1, a.workers)
    test = load_or_build(cache / f'test_{a.eval_transitions}_s{a.data_seed + 2}.pt', primitives,
                         a.eval_transitions, a.data_seed + 2, a.workers)
    train, val, test = (without_actions(d, primitives, a.exclude_actions) for d in (train, val, test))
    print('primitives', len(primitives), 'cells', len({cell(tuple(primitives[s])) for s in set(test['step'].tolist())}),
          'excluded actions', a.exclude_actions,
          'train', len(train['step']), 'val', len(val['step']), 'test', len(test['step']), flush=True)

    executor = RuleTokenExecutor(SIDE, SCHEMA.formal_dim, a.dim, a.layers).to(device)
    if a.init:
        state = torch.load(a.init, map_location=device, weights_only=False)
        executor.load_state_dict((state['models'] if 'models' in state else [state['model']])[0])
    opt = torch.optim.AdamW(executor.parameters(), lr=a.lr, weight_decay=.01)
    onehot = SCHEMA.onehot(primitives).to(device)
    best, history = None, []
    resume_path = out / 'resume.pt'
    identity = {'kind': 'v2_primitives', 'seed': a.seed, 'layers': a.layers, 'dim': a.dim,
                'batch': a.batch, 'lr': a.lr, 'init': a.init, 'tag': a.tag,
                'exclude_actions': a.exclude_actions, 'annotations_hash': hashes[a.annotations]}
    start_step = 0
    if resume_path.exists():
        start_step, best, history = load_resume(resume_path, model=executor, optimizer=opt, rng=rng,
                                                identity=identity)
        print(f'Resumed {resume_path} after step {start_step}', flush=True)
    count = len(train['step'])
    for step in range(start_step + 1, a.steps + 1):
        executor.train()
        index = torch.tensor([rng.randrange(count) for _ in range(a.batch)])
        x, y = train['x'][index].long().to(device), train['y'][index].long().to(device)
        token = executor.rule_token(onehot[train['step'][index].to(device)])
        loss = grid_loss(executor.execute(x, token), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(executor.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            val_loss = validation_loss(executor, val, primitives, device)
            history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val_loss})
            print(history[-1], flush=True)
            if best is None or val_loss < best[0]:
                best = (val_loss, step, copy.deepcopy(executor.state_dict()))
        if step % a.checkpoint_every == 0 or step == a.steps:
            save_resume(resume_path, step=step, model=executor, optimizer=opt, best=best,
                        history=history, rng=rng, identity=identity)
    executor.load_state_dict(best[2])

    results = {'test': cell_accuracy(executor, test, primitives, device),
               'val': cell_accuracy(executor, val, primitives, device)}
    passed = {name: r['exact'] >= a.gate for name, r in results['test']['cells'].items()}
    results['gate'] = {'threshold': a.gate, 'all_cells_pass': all(passed.values()),
                       'failing_cells': sorted(name for name, ok in passed.items() if not ok)}
    print('test overall', round(results['test']['overall'], 3), 'failing cells', results['gate']['failing_cells'],
          flush=True)

    torch.save({'model': executor.state_dict(), 'config': executor.config, 'best_step': best[1],
                'primitives': [list(p) for p in primitives]}, out / 'executor.pt')
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'best_step': best[1], 'best_val_loss': best[0], 'history': history,
        'primitives': len(primitives), 'train_transitions': len(train['step']),
        'excluded_actions': a.exclude_actions, 'initialised_from': a.init or None,
        'dropped_samples': {'train': train['dropped'], 'val': val['dropped'], 'test': test['dropped']},
        'parameters': sum(p.numel() for p in executor.parameters()),
        'sampling': 'cells uniform, then primitive uniform within the cell; fresh random grids',
        'evaluation_tasks_read': False, 'selection': 'validation transition loss'})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {a.annotations: sha256(a.annotations)},
                                    'wall_seconds': time.time() - started})
    resume_path.unlink(missing_ok=True)
    print('Completed primitive stage in', round(time.time() - started, 1), 'seconds')


def run_measure(a):
    """Per-cell accuracy of an existing executor on the same fresh primitive test set (e.g. the old v2 run)."""
    device = torch.device(a.device)
    primitives = training_primitives(a.annotations)
    test = load_or_build(Path(a.cache_dir) / f'test_{a.eval_transitions}_s{a.data_seed + 2}.pt', primitives,
                         a.eval_transitions, a.data_seed + 2, a.workers)
    state = torch.load(a.executor, map_location=device, weights_only=False)
    executor = RuleTokenExecutor(**state['config']).to(device)
    executor.load_state_dict((state['models'] if 'models' in state else [state['model']])[0])
    result = cell_accuracy(executor, test, primitives, device)
    write_json(Path(a.measure_out), {'executor': a.executor, 'test': result})
    print('overall', round(result['overall'], 3), 'worst', result['worst_cell'])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'measure'])
    p.add_argument('--annotations', default='data/synthetic_objects_v1/annotations.json')
    p.add_argument('--cache-dir', default='data/synthetic_objects_v1_primitives')
    p.add_argument('--out-root', default='runs/v2_primitives')
    p.add_argument('--train-transitions', type=int, default=120000)
    p.add_argument('--eval-transitions', type=int, default=6000)
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--checkpoint-every', type=int, default=1000)
    p.add_argument('--gate', type=float, default=.9)
    p.add_argument('--init', default='')
    p.add_argument('--exclude-actions', nargs='*', default=[])
    p.add_argument('--tag', default='')
    p.add_argument('--executor', default='runs/stepwise_objects/stepwise_final_seed0/executor.pt')
    p.add_argument('--measure-out', default='runs/v2_primitives/before_stepwise_final_seed0.json')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'train': run_train, 'measure': run_measure}[args.command](args)

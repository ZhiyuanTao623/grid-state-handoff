"""v1 concept data whose held-out operation pairs are balanced by state dependence.

A two-primitive rule is *state dependent* when the second primitive must read the grid the first one
produced: executing the two in the reverse order gives a different result. The composable v1 rules contain
an unusually clean instance of this axis inside a single operation pair. For ``reflect+translate``:

    vertical reflection (mirrors columns)   + left/right shift -> order matters
    vertical reflection                     + up/down shift    -> order does not matter
    horizontal reflection (mirrors rows)    + up/down shift    -> order matters
    horizontal reflection                   + left/right shift -> order does not matter
    main/anti diagonal reflection           + any shift        -> order matters

Excluding the held translation parameters this yields 8 order-dependent and 8 order-free vectors built from
the same two primitives, the same reflection axes, the same directions and the same shift amounts. Holding
out the whole ``reflect+translate`` pair therefore gives two evaluation sets that differ only in whether
execution has to update and re-read an intermediate visual state (``core_contrast`` in the annotations).

Three further pairs are held out for a family-level replication: ``rotate+translate`` (dependent),
``recolor_nonzero+rotate`` and ``mask+recolor_exact`` (both order free). Everything else - the held
parameters, the split names, the tasks per vector - matches ``prepare_concept_synthetic``, so the executors
train on this data with no code changes. Training never sees a held pair; these tasks are evaluation only.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .concept_schemas import V1Schema
from .data import write_json
from .prepare_concept_synthetic import (CONSTRAINTS, EmptyCropError, NAMES, all_vectors, descriptions,
                                        family_pairs, held_parameter, make_task, operations, program,
                                        random_grid, value)

SCHEMA = V1Schema()
HELD_PAIRS = {frozenset(p) for p in (('reflect', 'translate'), ('rotate', 'translate'),
                                     ('recolor_nonzero', 'rotate'), ('mask', 'recolor_exact'))}
CORE_PAIR = frozenset(('reflect', 'translate'))
CORE_AXES = ('vertical', 'horizontal')
ORDER_TRIALS = 8


def execute(grid, steps):
    x = np.asarray(grid)
    for step in steps:
        x = SCHEMA.apply_step(x, step)
    return x


def order_matters(vec, rng, trials=ORDER_TRIALS):
    """Fraction of sampled grids where executing the primitives in the reverse order changes the result."""
    steps = SCHEMA.decompose(vec)
    if len(steps) != 2:
        return None
    diff = total = 0
    for _ in range(trials):
        grid = random_grid(vec, rng)
        try:
            forward, backward = execute(grid, steps), execute(grid, steps[::-1])
        except EmptyCropError:
            continue
        total += 1
        diff += int(forward.shape != backward.shape or not np.array_equal(forward, backward))
    return None if not total else diff / total


def state_dependence(rate):
    if rate is None:
        return None
    return 'dependent' if rate == 1 else 'independent' if rate == 0 else 'mixed'


def is_core(vec):
    """One of the 16 matched reflect+translate vectors (same axes, directions and amounts in both classes)."""
    return set(operations(vec)) == set(CORE_PAIR) and value(vec, 'reflect') in CORE_AXES


def held_pair_of(vec):
    held = family_pairs(vec) & HELD_PAIRS
    return '+'.join(sorted(next(iter(held)))) if held else None


def vector_groups():
    """seen: 1-2 operations, no held parameter or pair; the rest are OOD groups (as in prepare_concept_synthetic)."""
    groups = {'seen': [], 'ood_param': [], 'ood_pair': [], 'ood_depth': []}
    for vec in all_vectors():
        k = len(operations(vec))
        if not 1 <= k <= 3:
            continue
        if held_parameter(vec):
            if k == 1:
                groups['ood_param'].append(vec)
        elif family_pairs(vec) & HELD_PAIRS:
            if k == 2:
                groups['ood_pair'].append(vec)
        elif k <= 2:
            groups['seen'].append(vec)
        else:
            groups['ood_depth'].append(vec)
    return groups


def generate(out, seed=0, single_train=16, single_eval=4, pair_train=3, pair_eval=1,
             ood_param_tasks=12, ood_tasks=3, core_tasks=12, depth_vectors=60):
    rng = random.Random(seed)
    groups = vector_groups()
    plan = []
    for vec in groups['seen']:
        n_train, n_eval = ((single_train, single_eval) if len(operations(vec)) == 1
                           else (pair_train, pair_eval))
        plan += [(vec, 'train')] * n_train + [(vec, 'val')] * n_eval + [(vec, 'test')] * n_eval
    plan += [(vec, 'ood_param') for vec in groups['ood_param'] for _ in range(ood_param_tasks)]
    plan += [(vec, 'ood_pair') for vec in groups['ood_pair']
             for _ in range(core_tasks if is_core(vec) else ood_tasks)]
    depth = rng.sample(groups['ood_depth'], min(depth_vectors, len(groups['ood_depth'])))
    plan += [(vec, 'ood_depth') for vec in depth for _ in range(ood_tasks)]

    rates = {vec: order_matters(vec, rng) for vec in {v for v, _ in plan}}
    visual, annotations = [], []
    for vec, split in plan:
        pairs = make_task(vec, rng)
        tid = f'S{rng.getrandbits(80):020x}'
        visual.append({'task_id': tid, 'split': split, 'train': pairs[:4], 'test': pairs[4:]})
        annotations.append({
            'task_id': tid, 'concept_vector': list(vec), 'concepts': dict(zip(NAMES, vec)),
            'active_operations': operations(vec), 'program': program(vec), 'descriptions': descriptions(vec),
            'state_dependence': state_dependence(rates[vec]), 'order_matters_rate': rates[vec],
            'core_contrast': is_core(vec), 'held_pair': held_pair_of(vec),
            'source': 'concept_synthetic_state_dependence_generator'})
    rng.shuffle(visual)

    counts = {s: sum(r['split'] == s for r in visual)
              for s in ('train', 'val', 'test', 'ood_param', 'ood_pair', 'ood_depth')}
    core = [a for a in annotations if a['core_contrast']]
    strata = Counter((a['state_dependence'], a['core_contrast']) for a in annotations if a['held_pair'])
    out = Path(out)
    write_json(out / 'visual.json', visual)
    write_json(out / 'annotations.json', annotations)
    write_json(out / 'provenance.json', {
        'seed': seed, 'grid_height_width_range': [8, 14], 'constraints': list(CONSTRAINTS),
        'held_pairs': sorted('+'.join(sorted(p)) for p in HELD_PAIRS),
        'state_dependence': {
            'definition': 'executing the two primitives in the reverse order changes the result',
            'measured_on': f'{ORDER_TRIALS} sampled grids per vector',
            'labels': 'dependent = every grid differs, independent = no grid differs, mixed = in between'},
        'core_contrast': {
            'pair': '+'.join(sorted(CORE_PAIR)), 'axes': list(CORE_AXES),
            'vectors': {k: sum(a['state_dependence'] == k for a in core) // max(core_tasks, 1)
                        for k in ('dependent', 'independent')},
            'tasks': {k: sum(a['state_dependence'] == k for a in core) for k in ('dependent', 'independent')},
            'matched_on': 'both classes use the same reflection axes, shift directions and shift amounts'},
        'ood_pair_strata': {f'{d}|{"core" if c else "family"}': n for (d, c), n in sorted(strata.items(),
                                                                                          key=lambda kv: str(kv[0]))},
        'vectors_per_group': {k: len(v) for k, v in vector_groups().items()},
        'tasks_per_split': counts,
        'identifiability': 'the 4 demonstrations of every task are consistent with exactly one valid vector',
        'use': 'held pairs are evaluation only; models are trained on the train split alone'})
    print({'tasks': len(visual), 'splits': counts,
           'core_tasks': {k: sum(a['state_dependence'] == k for a in core) for k in ('dependent', 'independent')}})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/synthetic_concepts_v1_state')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--ood-tasks', type=int, default=3)
    p.add_argument('--core-tasks', type=int, default=12)
    p.add_argument('--depth-vectors', type=int, default=60)
    a = p.parse_args()
    generate(a.out, a.seed, ood_tasks=a.ood_tasks, core_tasks=a.core_tasks, depth_vectors=a.depth_vectors)

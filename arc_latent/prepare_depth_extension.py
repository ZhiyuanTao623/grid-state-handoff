"""Evaluation-only 4- and 5-primitive compositions for the v1 composable concept data.

v1 holds out four operation pairs (rotate+translate, reflect+recolor_nonzero, translate+mask, recolor_exact+crop).
They constrain each other so tightly that only 12 four-operation vectors (one family combination, all with crop)
have every operation pair seen in training, and no five-operation vector does. Therefore:

- ``ood_depth4`` / ``ood_depth5``: vectors with the requested number of operations and no held parameter
  combination; held operation pairs ARE allowed. Every task records how many of its operation pairs were never
  seen in training (``unseen_operation_pairs``) and whether it contains crop, so results can be stratified.
- ``ood_depth4_strict``: tasks from the 12 four-operation vectors whose operation pairs were all seen in training.

Every task is identifiable from its four demonstrations (``make_task``). The training data are unchanged; these
tasks are only used to evaluate how executors scale with chain length. Every 5-operation vector contains crop.
"""
import argparse
import random
from pathlib import Path

from .data import write_json
from .prepare_concept_synthetic import (NAMES, all_vectors, descriptions, family_pairs, held_parameter, make_task,
                                        operations, program, vector_groups)


def seen_operation_pairs():
    return set().union(*(family_pairs(v) for v in vector_groups()['seen']))


def extension_vectors(depth, seen_pairs=None, strict=False):
    if seen_pairs is None:
        seen_pairs = seen_operation_pairs()
    return [v for v in all_vectors() if len(operations(v)) == depth and not held_parameter(v)
            and (not strict or family_pairs(v) <= seen_pairs)]


def generate(out, seed=0, per_depth=120, strict_tasks=60):
    rng = random.Random(seed)
    seen_pairs = seen_operation_pairs()
    visual, annotations, info = [], [], {}
    plan = [('ood_depth4', 4, False, per_depth), ('ood_depth5', 5, False, per_depth),
            ('ood_depth4_strict', 4, True, strict_tasks)]
    for split, depth, strict, count in plan:
        pool = extension_vectors(depth, seen_pairs, strict)
        made = skipped = 0
        while pool and made < count and skipped < count * 5:
            vec = rng.choice(pool)
            try:
                pairs = make_task(vec, rng)
            except RuntimeError:
                skipped += 1
                continue
            tid = f'D{depth}{"s" if strict else "l"}{rng.getrandbits(72):018x}'
            visual.append({'task_id': tid, 'split': split, 'train': pairs[:4], 'test': pairs[4:]})
            annotations.append({'task_id': tid, 'concept_vector': list(vec), 'concepts': dict(zip(NAMES, vec)),
                                'active_operations': operations(vec), 'program': program(vec),
                                'descriptions': descriptions(vec), 'contains_crop': 'crop' in operations(vec),
                                'unseen_operation_pairs': len(family_pairs(vec) - seen_pairs),
                                'source': 'concept_synthetic_depth_extension'})
            made += 1
        split_ann = [a for a, r in zip(annotations, visual) if r['split'] == split]
        info[split] = {'candidate_vectors': len(pool), 'tasks': made, 'unidentifiable_vectors_skipped': skipped,
                       'tasks_with_crop': sum(a['contains_crop'] for a in split_ann),
                       'unseen_pair_histogram': {str(k): sum(a['unseen_operation_pairs'] == k for a in split_ann)
                                                 for k in sorted({a['unseen_operation_pairs'] for a in split_ann})}}
    out = Path(out)
    write_json(out / 'visual.json', visual)
    write_json(out / 'annotations.json', annotations)
    write_json(out / 'provenance.json', {
        'seed': seed, 'per_depth': per_depth, 'strict_tasks': strict_tasks, 'info': info,
        'criteria': {'ood_depth4/ood_depth5': ['requested number of operations', 'no held parameter combination',
                                               'held operation pairs allowed and counted per task'],
                     'ood_depth4_strict': ['4 operations', 'no held parameter combination',
                                           'every operation pair occurs in training vectors'],
                     'all': ['four demonstrations identify exactly one valid vector']},
        'use': 'evaluation only; models are not trained on these tasks'})
    print(info)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/synthetic_concepts_v1_depth45')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--per-depth', type=int, default=120)
    p.add_argument('--strict-tasks', type=int, default=60)
    a = p.parse_args()
    generate(a.out, a.seed, a.per_depth, a.strict_tasks)

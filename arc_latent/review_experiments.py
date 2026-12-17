"""Summaries requested by the state-handoff paper review.

This script evaluates existing matched checkpoints by held-out PAIR type and
combines those results with the matched intermediate-state probe.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import write_json
from .stepwise_executor import (FAMILIES, build_steps, evaluate, family_index,
                                load_executors, load_split_data, query_items)


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()), 'std': float(values.std(ddof=0)),
            'values': values.tolist()}


def pair_breakdown(a):
    setup = SimpleNamespace(visual=a.visual, annotations=a.annotations, side=a.side)
    annotations, rows, _, parts = load_split_data(setup)
    data = build_steps(rows, annotations, a.side)
    pair_ids = parts['ood_pair']
    groups = defaultdict(list)
    for tid in pair_ids:
        key = ' -> '.join(FAMILIES[family_index(step)] for step in data[tid]['steps'])
        groups[key].append(tid)
    result = {'pair_types': len(groups), 'tasks': len(pair_ids),
              'task_counts': {key: len(ids) for key, ids in sorted(groups.items())},
              'interfaces': {}}
    variants = {'latent': ('segmented_latent', 'segmented'),
                'grid_state': ('stepwise_final', 'hard')}
    device = torch.device(a.device)
    for label, (variant, mode) in variants.items():
        per_seed = {}
        for seed in a.seeds:
            path = Path(a.executor_root) / f'{variant}_seed{seed}' / 'executor.pt'
            executors = load_executors(path, device)
            correct, _, _ = evaluate(executors, query_items(data, pair_ids), device, mode)
            per_seed[str(seed)] = {
                key: sum(correct[tid] for tid in tids) / len(tids)
                for key, tids in sorted(groups.items())
            }
            per_seed[str(seed)]['all'] = sum(correct.values()) / len(correct)
        result['interfaces'][label] = {
            key: mean_std([per_seed[str(seed)][key] for seed in a.seeds])
            for key in list(sorted(groups)) + ['all']
        }
        result['interfaces'][label]['per_seed'] = per_seed
    return result


def probe_summary(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    result = {'samples': raw['samples'], 'sources': {}}
    for source in ('latent_h1', 'grid_state_first'):
        entries = [value for key, value in raw['sources'].items()
                   if key.startswith(source + '|')]
        result['sources'][source] = {}
        for split in ('test', 'pair', 'depth'):
            result['sources'][source][split] = {
                metric: mean_std([entry[split][metric]['exact'] for entry in entries])
                for metric in ('linear_probe', 'native_head')
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--executor-root', default='runs/stepwise_executor')
    p.add_argument('--probe', default='runs/latent_interface_probe/results.json')
    p.add_argument('--output', default='runs/review_experiments/results.json')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    output = {'pair_breakdown': pair_breakdown(a),
              'probe': probe_summary(a.probe)}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, output)
    print('Wrote', out)


if __name__ == '__main__':
    main()

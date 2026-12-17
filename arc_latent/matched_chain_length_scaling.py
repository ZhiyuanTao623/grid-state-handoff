"""Evaluate matched latent-handoff and grid-state executors across program length.

This is evaluation-only. It reuses the fixed dataset produced by
``chain_length_scaling.py`` and the five matched checkpoints used in the primary
state-interface comparison. Grid-state execution uses hard predicted-grid
feedback; latent execution passes hidden pixel states directly between segments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import torch

from .data import read_json, write_json
from . import stepwise_executor as se


def exact(pred, target):
    return (pred == target).flatten(1).all(1)


def dataset_hash(path):
    payload = json.dumps(json.loads(Path(path).read_text(encoding='utf-8')),
                         sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def load_items(path):
    raw = read_json(path)
    return {
        tid: {
            **item,
            'steps': [tuple(step) for step in item['steps']],
            'states': [torch.tensor(state, dtype=torch.long) for state in item['states']],
        }
        for tid, item in raw.items()
    }


@torch.no_grad()
def evaluate_pair(grid_model, latent_model, items, device, batch):
    records = {}
    groups = defaultdict(list)
    for tid, item in items.items():
        groups[item['k']].append(tid)

    for k, tids in sorted(groups.items()):
        for start in range(0, len(tids), batch):
            chunk = tids[start:start + batch]
            states = [torch.stack([items[tid]['states'][j] for tid in chunk]).to(device)
                      for j in range(k + 1)]
            step_lists = [items[tid]['steps'] for tid in chunk]

            grid_current = states[0]
            grid_step_exact = []
            for j in range(k):
                logits = se.apply_step([grid_model], grid_current,
                                       [steps[j] for steps in step_lists], 'hard', device)
                grid_current = logits.argmax(1)
                grid_step_exact.append(exact(grid_current, states[j + 1]))

            tokens = torch.stack([
                latent_model.rule_token(se.onehot_slots([steps[j] for steps in step_lists]).to(device))
                for j in range(k)
            ], 1)
            latent_final, latent_intermediate = latent_model.execute_segmented_with_intermediates(
                states[0], tokens)
            latent_logits = latent_intermediate + [latent_final]
            latent_step_exact = [exact(logits.argmax(1), states[j + 1])
                                 for j, logits in enumerate(latent_logits)]

            grid_final = exact(grid_current, states[-1])
            latent_final_exact = exact(latent_final.argmax(1), states[-1])
            for i, tid in enumerate(chunk):
                records[tid] = {
                    'k': k,
                    'regime': items[tid]['regime'],
                    'grid_final': bool(grid_final[i]),
                    'latent_final': bool(latent_final_exact[i]),
                    'grid_state_by_step': [bool(value[i]) for value in grid_step_exact],
                    'latent_readout_by_step': [bool(value[i]) for value in latent_step_exact],
                }
    return records


def rate(values):
    values = [float(value) for value in values]
    return sum(values) / len(values)


def summarize_seed(records):
    summary = {}
    for k in sorted({record['k'] for record in records.values()}):
        rows = [record for record in records.values() if record['k'] == k]
        summary[str(k)] = {
            'tasks': len(rows),
            'regime': rows[0]['regime'],
            'grid_final': rate(row['grid_final'] for row in rows),
            'latent_final': rate(row['latent_final'] for row in rows),
            'grid_state_by_step': [rate(row['grid_state_by_step'][j] for row in rows)
                                   for j in range(k)],
            'latent_readout_by_step': [rate(row['latent_readout_by_step'][j] for row in rows)
                                       for j in range(k)],
        }
    return summary


def aggregate(seed_summaries):
    output = {}
    for k in seed_summaries[0]:
        row = {
            'tasks_per_seed': seed_summaries[0][k]['tasks'],
            'regime': seed_summaries[0][k]['regime'],
        }
        for metric in ('grid_final', 'latent_final'):
            values = [summary[k][metric] for summary in seed_summaries]
            row[metric] = {
                'mean': mean(values),
                'sample_std': stdev(values) if len(values) > 1 else 0.0,
                'per_seed': values,
            }
        output[k] = row
    return output


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    se.set_schema('v1')
    items = load_items(args.dataset)
    root = Path(args.checkpoint_root)
    all_records = {}
    summaries = []
    checkpoint_pairs = []

    for seed in args.seeds:
        grid_path = root / f'stepwise_final_seed{seed}' / 'executor.pt'
        latent_path = root / f'segmented_latent_seed{seed}' / 'executor.pt'
        if not grid_path.exists() or not latent_path.exists():
            raise FileNotFoundError(f'Missing matched checkpoints for seed {seed}')
        grid_model = se.load_executors(grid_path, device)[0]
        latent_model = se.load_executors(latent_path, device)[0]
        records = evaluate_pair(grid_model, latent_model, items, device, args.batch)
        summary = summarize_seed(records)
        all_records[str(seed)] = records
        summaries.append(summary)
        checkpoint_pairs.append({'seed': seed, 'grid': str(grid_path), 'latent': str(latent_path)})
        print('seed', seed, {k: {'grid': round(v['grid_final'], 4),
                                'latent': round(v['latent_final'], 4)}
                             for k, v in summary.items()}, flush=True)

    result = {
        'protocol': {
            'dataset': args.dataset,
            'dataset_sha256': dataset_hash(args.dataset),
            'checkpoint_pairs': checkpoint_pairs,
            'seeds': args.seeds,
            'grid_feedback': 'hard predicted-grid re-entry',
            'latent_feedback': 'hidden pixel states passed directly between segments',
            'selection': 'existing validation-selected checkpoints; evaluation-only',
        },
        'aggregate': aggregate(summaries),
        'per_seed_summary': dict(zip(map(str, args.seeds), summaries)),
        'records': all_records,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    print('Wrote', out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='runs/chain_length_scaling/dataset.json')
    p.add_argument('--checkpoint-root', default='runs/stepwise_executor')
    p.add_argument('--output', default='runs/matched_chain_length_scaling/results.json')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    run(parser().parse_args())

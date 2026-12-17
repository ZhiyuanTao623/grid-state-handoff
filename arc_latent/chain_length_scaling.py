"""Evaluation-only chain-length scaling for the frozen v1 whole-task executor.

The existing v1 specification has one slot per operation family.  Under its validity
constraints, a no-crop whole-program token can express at most four primitives.  We
therefore evaluate two pre-registered regimes:

* K=1..4: no-crop programs representable by a whole-program token.  Compare one-call
  execution, primitive-aligned self-rollout, and reference-state local competence.
* K=5..6: explicit primitive sequences sampled from the same validation-selected
  primitive whitelist.  These rows measure rollout stability and local competence;
  no unavailable whole-program token is fabricated.

The primitive whitelist is selected only on the original validation split.  A primitive
vector must reach the requested pooled exact-grid threshold across the existing frozen A
checkpoints.  New evaluation tasks never enter whitelist selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .data import canvas, read_json, write_json
from .prepare_concept_synthetic import (CONCEPTS, INDEX, all_vectors, held_parameter, is_valid, make_task,
                                        operations, random_grid)
from . import stepwise_executor as se


def vector_key(vec):
    return ','.join(map(str, vec))


def exact(pred, target):
    return (pred == target).flatten(1).all(1)


def checkpoint_paths(a):
    base = se.parser().parse_args(['attribution_diagnose'])
    return [se.single_shot_executor_path(base, seed) for seed in a.seeds]


@torch.no_grad()
def select_primitives(a, device):
    """Select atomic vectors using only original validation queries."""
    base = se.parser().parse_args(['attribution_diagnose'])
    annotations, rows, _, parts = se.load_split_data(base)
    by_id = {r['task_id']: r for r in rows}
    tids = [tid for tid in parts['val'] if len(se.decompose(annotations[tid]['concept_vector'])) == 1]
    data = se.build_steps([by_id[tid] for tid in tids], annotations, base.side)
    counts = defaultdict(lambda: Counter(total=0, correct=0))
    per_seed = {}
    for seed, path in zip(a.seeds, checkpoint_paths(a)):
        model = se.load_executors(path, device)[0]
        seed_counts = defaultdict(lambda: Counter(total=0, correct=0))
        for start in range(0, len(tids), a.batch):
            chunk = tids[start:start + a.batch]
            x = torch.stack([data[t]['query'][0] for t in chunk]).to(device)
            y = torch.stack([data[t]['query'][-1] for t in chunk]).to(device)
            vecs = [data[t]['vector'] for t in chunk]
            token = model.rule_token(se.onehot_slots(vecs).to(device))
            ok = exact(model.execute(x, token).argmax(1), y).cpu().tolist()
            for vec, good in zip(vecs, ok):
                key = vector_key(vec)
                counts[key]['total'] += 1
                counts[key]['correct'] += int(good)
                seed_counts[key]['total'] += 1
                seed_counts[key]['correct'] += int(good)
        per_seed[str(seed)] = {k: {'correct': c['correct'], 'total': c['total'],
                                   'accuracy': c['correct'] / c['total']}
                                for k, c in seed_counts.items()}
    approved = {k for k, c in counts.items() if c['total'] and c['correct'] / c['total'] >= a.threshold}
    summary = {k: {'correct': c['correct'], 'total': c['total'], 'accuracy': c['correct'] / c['total'],
                   'approved': k in approved}
               for k, c in sorted(counts.items())}
    if not approved:
        raise RuntimeError('Validation threshold selected no primitive vectors')
    return approved, {'threshold': a.threshold, 'split': 'val', 'tasks': len(tids), 'pooled': summary,
                      'per_seed': per_seed, 'approved': sorted(approved)}


def composite_candidates(k, approved):
    out = []
    for vec in all_vectors():
        if len(operations(vec)) != k or vec[INDEX['crop']] or held_parameter(vec):
            continue
        if all(vector_key(step) in approved for step in se.decompose(vec)):
            out.append(tuple(vec))
    return out


def make_representable_items(a, approved):
    rng = random.Random(a.data_seed)
    items, provenance = {}, {}
    for k in range(1, 5):
        pool = composite_candidates(k, approved)
        if not pool:
            raise RuntimeError(f'No representable K={k} vectors survive whitelist selection')
        made = attempts = 0
        while made < a.tasks_per_length and attempts < a.tasks_per_length * 30:
            attempts += 1
            vec = rng.choice(pool)
            try:
                pairs = make_task(vec, rng)
            except RuntimeError:
                continue
            pair = pairs[-1]
            grids = [np.asarray(pair['input'])]
            for step in se.decompose(vec):
                grids.append(se.apply_concepts(grids[-1], step))
            if np.array_equal(grids[0], grids[-1]):
                continue
            tid = f'K{k}r{made:04d}'
            items[tid] = {'k': k, 'regime': 'representable', 'vector': list(vec),
                          'steps': [list(s) for s in se.decompose(vec)],
                          'states': [canvas(g.tolist(), a.side) for g in grids]}
            made += 1
        if made != a.tasks_per_length:
            raise RuntimeError(f'Generated only {made}/{a.tasks_per_length} representable K={k} tasks')
        provenance[str(k)] = {'candidate_vectors': len(pool), 'tasks': made, 'attempts': attempts}
    return items, provenance


def _random_grid_for_steps(steps, rng):
    h, w = rng.randint(8, 14), rng.randint(8, 14)
    required = [s[INDEX['recolor_source']] for s in steps if s[INDEX['recolor_source']]]
    palette = list(dict.fromkeys(required))
    remaining = [c for c in range(1, 10) if c not in palette]
    rng.shuffle(remaining)
    palette = (palette + remaining)[:max(3, len(palette))]
    density = rng.uniform(.25, .45)
    grid = np.asarray([[rng.choice(palette) if rng.random() < density else 0 for _ in range(w)]
                       for _ in range(h)], dtype=np.int64)
    grid[h // 2, w // 2] = palette[0]
    return grid


def make_explicit_items(a, approved):
    rng = random.Random(a.data_seed + 9173)
    atomic = [tuple(map(int, k.split(','))) for k in sorted(approved)]
    # Crop is excluded by construction; validation vectors are atomic and non-held.
    atomic = [v for v in atomic if not v[INDEX['crop']] and not held_parameter(v)]
    items, provenance = {}, {}
    for k in (5, 6):
        made = attempts = 0
        while made < a.tasks_per_length and attempts < a.tasks_per_length * 500:
            attempts += 1
            steps = [rng.choice(atomic) for _ in range(k)]
            # Avoid immediate duplicate requests, which are often idempotent rather than compositional.
            if any(steps[i] == steps[i - 1] for i in range(1, k)):
                continue
            grid = _random_grid_for_steps(steps, rng)
            states = [grid]
            valid = True
            for step in steps:
                nxt = se.apply_concepts(states[-1], step)
                if np.array_equal(nxt, states[-1]) or not np.any(nxt):
                    valid = False
                    break
                states.append(nxt)
            if not valid or np.array_equal(states[0], states[-1]):
                continue
            tid = f'K{k}s{made:04d}'
            items[tid] = {'k': k, 'regime': 'explicit_sequence', 'vector': None,
                          'steps': [list(s) for s in steps],
                          'states': [canvas(g.tolist(), a.side) for g in states]}
            made += 1
        if made != a.tasks_per_length:
            raise RuntimeError(f'Generated only {made}/{a.tasks_per_length} explicit K={k} tasks')
        provenance[str(k)] = {'atomic_vectors': len(atomic), 'tasks': made, 'attempts': attempts,
                              'constraints': ['no crop', 'no immediate duplicate primitive',
                                              'every reference step changes the grid',
                                              'no empty intermediate state', 'non-identity final program']}
    return items, provenance


def serializable_items(items):
    return {tid: {**item, 'states': [state.tolist() for state in item['states']]}
            for tid, item in items.items()}


def dataset_hash(items):
    payload = json.dumps(serializable_items(items), sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


@torch.no_grad()
def evaluate_seed(model, items, device, batch):
    records = {}
    groups = defaultdict(list)
    for tid, item in items.items():
        groups[item['k']].append(tid)
    for k, tids in sorted(groups.items()):
        for start in range(0, len(tids), batch):
            chunk = tids[start:start + batch]
            states = [torch.stack([items[t]['states'][j] for t in chunk]).to(device) for j in range(k + 1)]
            step_lists = [[tuple(s) for s in items[t]['steps']] for t in chunk]
            local = torch.ones(len(chunk), dtype=torch.bool, device=device)
            local_steps = []
            for j in range(k):
                logits = se.apply_step([model], states[j], [sl[j] for sl in step_lists], 'hard', device)
                ok = exact(logits.argmax(1), states[j + 1])
                local &= ok
                local_steps.append(ok)
            current = states[0]
            rollout_steps = []
            prefix_alive = torch.ones(len(chunk), dtype=torch.bool, device=device)
            transition_given_correct = []
            for j in range(k):
                logits = se.apply_step([model], current, [sl[j] for sl in step_lists], 'hard', device)
                current = logits.argmax(1)
                ok = exact(current, states[j + 1])
                transition_given_correct.append((ok & prefix_alive, prefix_alive.clone()))
                prefix_alive &= ok
                rollout_steps.append(ok)
            rollout = exact(current, states[-1])
            whole = None
            if items[chunk[0]]['regime'] == 'representable':
                vecs = [items[t]['vector'] for t in chunk]
                token = model.rule_token(se.onehot_slots(vecs).to(device))
                whole = exact(model.execute(states[0], token).argmax(1), states[-1])
            for i, tid in enumerate(chunk):
                records[tid] = {
                    'k': k, 'regime': items[tid]['regime'], 'all_local': bool(local[i]),
                    'self_rollout': bool(rollout[i]), 'whole_task': None if whole is None else bool(whole[i]),
                    'local_steps': [bool(x[i]) for x in local_steps],
                    'rollout_steps': [bool(x[i]) for x in rollout_steps],
                    'transition_given_correct': [bool(num[i]) if bool(den[i]) else None
                                                 for num, den in transition_given_correct],
                }
    return records


def rate(values):
    vals = [float(v) for v in values if v is not None]
    return None if not vals else sum(vals) / len(vals)


def summarize_seed(records):
    out = {}
    for k in sorted({r['k'] for r in records.values()}):
        rs = [r for r in records.values() if r['k'] == k]
        local_members = [r for r in rs if r['all_local']]
        out[str(k)] = {
            'tasks': len(rs), 'regime': rs[0]['regime'],
            'all_local': rate(r['all_local'] for r in rs),
            'whole_task': rate(r['whole_task'] for r in rs),
            'self_rollout': rate(r['self_rollout'] for r in rs),
            'self_given_all_local': rate(r['self_rollout'] for r in local_members),
            'all_local_tasks': len(local_members),
            'local_by_step': [rate(r['local_steps'][j] for r in rs) for j in range(k)],
            'rollout_state_by_step': [rate(r['rollout_steps'][j] for r in rs) for j in range(k)],
            'transition_given_correct_prefix': [rate(r['transition_given_correct'][j] for r in rs)
                                                for j in range(k)],
        }
    return out


def aggregate(seed_summaries):
    result = {}
    for k in seed_summaries[0]:
        row = {'tasks_per_seed': seed_summaries[0][k]['tasks'], 'regime': seed_summaries[0][k]['regime']}
        for metric in ('all_local', 'whole_task', 'self_rollout', 'self_given_all_local'):
            vals = [s[k][metric] for s in seed_summaries if s[k][metric] is not None]
            row[metric] = {'mean': mean(vals), 'sample_std': stdev(vals) if len(vals) > 1 else 0.0,
                           'per_seed': vals} if vals else None
        row['all_local_tasks_per_seed'] = [s[k]['all_local_tasks'] for s in seed_summaries]
        result[k] = row
    return result


def plot_results(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ks = sorted(map(int, summary))
    colors = {'all_local': '#52514e', 'whole_task': '#eb6834', 'self_rollout': '#2a78d6'}
    labels = {'all_local': 'All-local competence', 'whole_task': 'Whole-task, one call',
              'self_rollout': 'Supplied rollout'}
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=220)
    styles = {
        'all_local': dict(marker='s', linestyle='--', markerfacecolor='white', markeredgewidth=1.5, zorder=4),
        'self_rollout': dict(marker='o', linestyle='-', zorder=3),
        'whole_task': dict(marker='D', linestyle='-', zorder=2),
    }
    for metric in ('all_local', 'self_rollout', 'whole_task'):
        x, y = [], []
        for k in ks:
            cell = summary[str(k)][metric]
            if cell is not None:
                x.append(k); y.append(100 * cell['mean'])
        ax.plot(x, y, linewidth=2, markersize=5.5, color=colors[metric], label=labels[metric],
                **styles[metric])
    ax.set(xlabel='Program length K', ylabel='Exact-grid accuracy (%)', xticks=ks, ylim=(-2, 102))
    ax.grid(axis='y', color='#e4e3de', linewidth=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='best')
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def run(a):
    torch.set_num_threads(4)
    device = torch.device(a.device)
    se.set_schema('v1')
    approved, whitelist = select_primitives(a, device)
    representable, representable_info = make_representable_items(a, approved)
    explicit, explicit_info = make_explicit_items(a, approved)
    items = {**representable, **explicit}
    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(out_root / 'dataset.json', serializable_items(items))
    write_json(out_root / 'whitelist.json', whitelist)
    seed_records, seed_summaries = {}, []
    for seed, path in zip(a.seeds, checkpoint_paths(a)):
        model = se.load_executors(path, device)[0]
        records = evaluate_seed(model, items, device, a.batch)
        summary = summarize_seed(records)
        seed_records[str(seed)] = records
        seed_summaries.append(summary)
        print('seed', seed, {k: {m: None if v is None else round(v, 4)
                                for m, v in row.items() if m in ('all_local', 'whole_task', 'self_rollout',
                                                                 'self_given_all_local')}
                             for k, row in summary.items()}, flush=True)
    result = {
        'protocol': {'data_seed': a.data_seed, 'tasks_per_length': a.tasks_per_length,
                     'validation_threshold': a.threshold, 'seeds': a.seeds, 'side': a.side,
                     'checkpoint_paths': [str(p) for p in checkpoint_paths(a)],
                     'dataset_sha256': dataset_hash(items),
                     'representable': representable_info, 'explicit_sequence': explicit_info,
                     'whole_task_scope': 'reported only for K=1..4, the no-crop programs representable by v1 slots'},
        'aggregate': aggregate(seed_summaries), 'per_seed_summary': dict(zip(map(str, a.seeds), seed_summaries)),
        'records': seed_records,
    }
    write_json(out_root / 'results.json', result)
    plot_results(result['aggregate'], Path(a.figure))
    print('Wrote', out_root / 'results.json', 'and', a.figure)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-root', default='runs/chain_length_scaling')
    p.add_argument('--figure', default='manuscript/figure_chain_length.pdf')
    p.add_argument('--tasks-per-length', type=int, default=240)
    p.add_argument('--threshold', type=float, default=.95)
    p.add_argument('--data-seed', type=int, default=20260921)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    run(parser().parse_args())

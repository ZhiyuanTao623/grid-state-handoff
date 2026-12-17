"""The missing link: the whole-task executor executes its own predicted intermediate states.

Everywhere else the composition recovery is shown with a *separately trained* stepwise executor, so the
evidence supports "an interface trained per primitive generalises better", not the stronger reading that the
whole-task model already holds the ability. This module tests the stronger claim directly.

Take the frozen single-shot executor A - no retraining, not one parameter changed - and, instead of one
forward from the whole concept token, feed it the primitive tokens one at a time, each time on the grid it
produced itself:

    h_1 = F_A(x, z_1),   h_2 = F_A(h_1, z_2),   ...

Everything here is evaluation only. ``run`` compares the two execution modes of the same weights on v1 and on
the narrowed v2 data; ``order`` repeats the shuffled-order control with A rolled out this way, which tests
whether the same weights follow the given order rather than a memorised answer.
"""
import argparse
import itertools
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .data import canvas, read_json, write_json
from . import stepwise_executor as se

DOMAINS = ('v1', 'v2')
MODES = (('single', '一次前向（完整 concept token）'), ('hard', '自串联（按 primitive 喂同一套参数）'))


def load_domain(domain, seeds, v2_checkpoints=None):
    """Evaluation tasks plus the single-shot checkpoints of one domain."""
    if domain == 'v1':
        se.set_schema('v1')
        a = se.parser().parse_args(['train'])
        annotations, rows, _, parts = se.load_split_data(a)
        by_id = {r['task_id']: r for r in rows}
        splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
        data = se.build_steps([by_id[t] for sp in splits for t in parts[sp]], annotations, a.side)
        paths = [se.single_shot_executor_path(a, s) for s in seeds]
        return annotations, by_id, {sp: parts[sp] for sp in splits}, data, paths, a.side
    from . import v2_composition as v2
    a = v2.parser().parse_args(['diagnose'])
    annotations, rows, parts, data = v2.load_task_data(a)
    by_id = {r['task_id']: r for r in rows}
    groups = {sp: parts[sp] for sp in ('test', 'ood_param', 'ood_pair', 'ood_depth')}
    for kind in ('cross_step', 'within_step'):
        groups[f'ood_pair:{kind}'] = [t for t in parts['ood_pair'] if annotations[t]['ood_pair_kind'] == kind]
    if v2_checkpoints:
        if len(v2_checkpoints) != len(seeds):
            raise ValueError('--v2-checkpoints must provide exactly one checkpoint per --seeds entry')
        paths = [Path(p) for p in v2_checkpoints]
    else:
        paths = [Path(a.out_root) / f'single_shot_seed{s}' / 'executor.pt' for s in seeds]
    return annotations, by_id, groups, data, paths, v2.SIDE


def run(a):
    device = torch.device(a.device)
    annotations, by_id, groups, data, paths, side = load_domain(
        a.domain, a.seeds, getattr(a, 'v2_checkpoints', None))
    results = {'tasks': {sp: len(tids) for sp, tids in groups.items()}, 'seeds': {}}
    for seed, path in zip(a.seeds, paths):
        executors = se.load_executors(path, device)
        seed_out = {}
        for mode, _ in MODES:
            entry = {}
            for sp, tids in groups.items():
                correct, _, _ = se.evaluate(executors, se.query_items(data, tids), device, mode)
                entry[sp] = {'correct': sum(correct[t] for t in tids), 'tasks': len(tids),
                             'task_exact': sum(correct[t] for t in tids) / max(len(tids), 1)}
            seed_out[mode] = entry
        results['seeds'][str(seed)] = {'executor': str(path), **seed_out}
        print(a.domain, seed, {sp: (round(seed_out['single'][sp]['task_exact'], 3),
                                    round(seed_out['hard'][sp]['task_exact'], 3)) for sp in groups}, flush=True)
    out = Path(a.out_root) / f'{a.domain}.json'
    write_json(out, results)
    print('Wrote', out)


def run_order(a):
    """Shuffled-order control for the self-rollout: does the same A follow the order it is given?"""
    device = torch.device(a.device)
    annotations, by_id, groups, data, paths, side = load_domain(
        a.domain, a.seeds, getattr(a, 'v2_checkpoints', None))
    splits = [sp for sp in ('test', 'ood_pair', 'ood_depth') if sp in groups]
    results = {'seeds': {}}
    for seed, path in zip(a.seeds, paths):
        executors = se.load_executors(path, device)
        seed_out = {}
        for split in splits:
            shuffled, meta, counts = {}, {}, Counter()
            for t in groups[split]:
                steps, query = data[t]['steps'], by_id[t]['test'][0]
                if len(steps) < 2:
                    continue
                for perm in itertools.permutations(range(len(steps))):
                    if perm == tuple(range(len(steps))):
                        continue
                    order = [steps[i] for i in perm]
                    try:
                        program = se.program_in_order(query['input'], order)
                    except ValueError:
                        counts['program_invalid'] += 1
                        continue
                    if program.tolist() == query['output']:
                        counts['commutative'] += 1
                        continue
                    key = f"{t}|{''.join(map(str, perm))}"
                    shuffled[key] = {'x': data[t]['query'][0], 'vector': data[t]['vector'], 'steps': order,
                                     'gold': canvas(program.tolist(), side)}
                    meta[key] = t
            if not shuffled:
                continue
            tasks = sorted({meta[k] for k in shuffled})
            correct_order = se.predict(executors, {t: se.query_items(data, [t])[t] for t in tasks}, device, 'hard')
            shuffled_pred = se.predict(executors, shuffled, device, 'hard')
            n = len(shuffled)
            seed_out[split] = {
                'noncommutative_instances': n, 'commutative_instances': counts['commutative'],
                'tasks': len(tasks),
                'correct_order_accuracy': sum(torch.equal(correct_order[t], data[t]['query'][-1])
                                              for t in tasks) / len(tasks),
                'shuffled_order_matches_correct_answer': sum(
                    torch.equal(shuffled_pred[k], data[meta[k]]['query'][-1]) for k in shuffled) / n,
                'shuffled_order_faithful': sum(torch.equal(shuffled_pred[k], shuffled[k]['gold'])
                                               for k in shuffled) / n}
            print(seed, split, {k: round(v, 3) for k, v in seed_out[split].items() if isinstance(v, float)}, flush=True)
        results['seeds'][str(seed)] = seed_out
    out = Path(a.out_root) / f'{a.domain}_order.json'
    write_json(out, results)
    print('Wrote', out)


def _control_items(data, tids, condition):
    """Build matched hard-feedback inference inputs without changing model weights."""
    items = se.query_items(data, tids)
    if condition == 'aligned':
        return items
    controlled = {}
    for tid, item in items.items():
        k = len(item['steps'])
        if condition == 'full_repeated':
            steps = [item['vector']] * k
        elif condition == 'first_repeated':
            steps = [item['steps'][0]] * k if k else []
        elif condition == 'last_repeated':
            steps = [item['steps'][-1]] * k if k else []
        else:
            raise ValueError(condition)
        controlled[tid] = {'x': item['x'], 'vector': item['vector'], 'steps': steps, 'gold': item['gold']}
    return controlled


def _symbolic_full_repeat(by_id, data, tids, side):
    """Reference states P(x), ..., P^K(x) when the whole program P is repeated K times."""
    references, invalid = {}, []
    for tid in tids:
        current = by_id[tid]['test'][0]['input']
        trajectory = []
        try:
            for _ in range(len(data[tid]['steps'])):
                current = se.program_in_order(current, data[tid]['steps'])
                trajectory.append(canvas(current.tolist(), side))
        except ValueError:
            invalid.append(tid)
            continue
        if trajectory and not torch.equal(trajectory[0], data[tid]['query'][-1]):
            raise ValueError(f'Whole-program reference disagrees with stored output for {tid}')
        references[tid] = trajectory
    return references, invalid


@torch.no_grad()
def _predict_full_repeat_trajectory(executors, data, tids, device, batch=256):
    """Frozen-A hard-feedback states when the same full-concept token is used on every call."""
    predictions = {}
    groups = defaultdict(list)
    for tid in tids:
        groups[len(data[tid]['steps'])].append(tid)
    model = executors[0]
    for k, group in groups.items():
        for start in range(0, len(group), batch):
            chunk = group[start:start + batch]
            x = torch.stack([data[tid]['query'][0] for tid in chunk]).to(device)
            token = model.rule_token(se.onehot_slots([data[tid]['vector'] for tid in chunk]).to(device))
            trajectories = [[] for _ in chunk]
            for _ in range(k):
                x = model.execute(x, token).argmax(1)
                for index, state in enumerate(x.cpu()):
                    trajectories[index].append(state)
            predictions.update(zip(chunk, trajectories))
    return predictions


def summarize_full_repeat(predictions, references):
    """Separate original-target accuracy, repeated-target fidelity, and trajectory fidelity."""
    tids = list(references)
    result = {'tasks': len(tids), 'program_target_changed': 0, 'per_call': []}
    bins = {'preserved': [], 'changed': []}
    original_correct = repeated_correct = trajectory_correct = 0
    max_calls = max((len(references[tid]) for tid in tids), default=0)
    per_call = [[0, 0] for _ in range(max_calls)]
    for tid in tids:
        refs, preds = references[tid], predictions[tid]
        if len(refs) != len(preds) or not refs:
            raise ValueError(f'Invalid repeated trajectory for {tid}')
        changed = not torch.equal(refs[-1], refs[0])
        bins['changed' if changed else 'preserved'].append(tid)
        result['program_target_changed'] += int(changed)
        original_correct += int(torch.equal(preds[-1], refs[0]))
        repeated_correct += int(torch.equal(preds[-1], refs[-1]))
        trajectory_correct += int(all(torch.equal(pred, ref) for pred, ref in zip(preds, refs)))
        for index, (pred, ref) in enumerate(zip(preds, refs)):
            per_call[index][0] += int(torch.equal(pred, ref))
            per_call[index][1] += 1
    n = max(len(tids), 1)
    result.update({
        'original_target_accuracy': original_correct / n,
        'repeated_target_accuracy': repeated_correct / n,
        'full_trajectory_accuracy': trajectory_correct / n,
        'per_call': [{'call': i + 1, 'correct': correct, 'tasks': total,
                      'accuracy': correct / max(total, 1)}
                     for i, (correct, total) in enumerate(per_call)],
        'by_symbolic_target': {},
    })
    for name, members in bins.items():
        denom = max(len(members), 1)
        result['by_symbolic_target'][name] = {
            'tasks': len(members),
            'original_target_accuracy': sum(torch.equal(predictions[t][-1], references[t][0])
                                            for t in members) / denom,
            'repeated_target_accuracy': sum(torch.equal(predictions[t][-1], references[t][-1])
                                            for t in members) / denom,
        }
    return result


def run_repeat_analysis(a):
    """Diagnose whether full-concept recurrence over-executes P or loses the repeated P^t trajectory."""
    device = torch.device(a.device)
    _, by_id, groups, data, paths, side = load_domain(
        a.domain, a.seeds, getattr(a, 'v2_checkpoints', None))
    reference_sets = {split: _symbolic_full_repeat(by_id, data, tids, side)
                      for split, tids in groups.items()}
    results = {
        'domain': a.domain,
        'description': ('Frozen A repeats the full concept K times with hard feedback. Predictions are scored '
                        'against both the original target P(x) and the symbolic repeated-program target P^K(x).'),
        'seeds': {},
    }
    for seed, path in zip(a.seeds, paths):
        started = time.perf_counter()
        executors = se.load_executors(path, device)
        seed_out = {'executor': str(path), 'splits': {}}
        for split, tids in groups.items():
            references, invalid = reference_sets[split]
            predictions = _predict_full_repeat_trajectory(executors, data, list(references), device)
            summary = summarize_full_repeat(predictions, references)
            summary.update({'all_tasks': len(tids), 'repeated_program_invalid': len(invalid)})
            seed_out['splits'][split] = summary
        if device.type == 'cuda':
            torch.cuda.synchronize()
        seed_out['elapsed_seconds'] = time.perf_counter() - started
        results['seeds'][str(seed)] = seed_out
        print(a.domain, seed, f"{seed_out['elapsed_seconds']:.1f}s", {
            split: (round(100 * values['original_target_accuracy'], 1),
                    round(100 * values['repeated_target_accuracy'], 1),
                    round(100 * values['full_trajectory_accuracy'], 1))
            for split, values in seed_out['splits'].items()
        }, flush=True)
    out = Path(a.out_root) / f'{a.domain}_repeat_analysis.json'
    write_json(out, results)
    print('Wrote', out)


def run_controls(a):
    """Matched frozen-A controls: same weights, K calls, and hard discrete feedback."""
    device = torch.device(a.device)
    annotations, by_id, groups, data, paths, side = load_domain(
        a.domain, a.seeds, getattr(a, 'v2_checkpoints', None))
    conditions = ('single', 'aligned', 'full_repeated', 'first_repeated', 'last_repeated')
    results = {
        'domain': a.domain,
        'description': 'Frozen A; identical checkpoint and hard discrete feedback for every K-call condition.',
        'tasks': {sp: len(tids) for sp, tids in groups.items()},
        'seeds': {},
    }
    for seed, path in zip(a.seeds, paths):
        started = time.perf_counter()
        executors = se.load_executors(path, device)
        seed_out = {'executor': str(path), 'conditions': {}}
        for condition in conditions:
            split_out = {}
            for sp, tids in groups.items():
                if condition == 'single':
                    items, mode = se.query_items(data, tids), 'single'
                else:
                    items, mode = _control_items(data, tids, condition), 'hard'
                correct, _, _ = se.evaluate(executors, items, device, mode)
                n = len(tids)
                split_out[sp] = {'correct': sum(correct.values()), 'tasks': n,
                                 'task_exact': sum(correct.values()) / max(n, 1)}
            seed_out['conditions'][condition] = split_out

        # Exhaustive non-identity permutations whose symbolic target changes.
        shuffled_out = {}
        for sp in ('test', 'ood_pair', 'ood_depth'):
            if sp not in groups:
                continue
            shuffled, original = {}, {}
            for tid in groups[sp]:
                steps = data[tid]['steps']
                if len(steps) < 2:
                    continue
                query = by_id[tid]['test'][0]
                for perm in itertools.permutations(range(len(steps))):
                    if perm == tuple(range(len(steps))):
                        continue
                    order = [steps[i] for i in perm]
                    try:
                        target = se.program_in_order(query['input'], order)
                    except ValueError:
                        continue
                    if target.tolist() == query['output']:
                        continue
                    key = f"{tid}|{''.join(map(str, perm))}"
                    shuffled[key] = {'x': data[tid]['query'][0], 'vector': data[tid]['vector'],
                                     'steps': order, 'gold': canvas(target.tolist(), side)}
                    original[key] = data[tid]['query'][-1]
            pred = se.predict(executors, shuffled, device, 'hard')
            n = len(shuffled)
            shuffled_out[sp] = {
                'instances': n,
                'matches_original': sum(torch.equal(pred[k], original[k]) for k in shuffled) / max(n, 1),
                'faithful_to_shuffled_target': sum(torch.equal(pred[k], shuffled[k]['gold'])
                                                   for k in shuffled) / max(n, 1),
            }
        seed_out['shuffled_changed_target'] = shuffled_out
        if device.type == 'cuda':
            torch.cuda.synchronize()
        seed_out['elapsed_seconds'] = time.perf_counter() - started
        results['seeds'][str(seed)] = seed_out
        print(a.domain, seed, f"{seed_out['elapsed_seconds']:.1f}s", {
            c: tuple(round(100 * seed_out['conditions'][c][sp]['task_exact'], 1)
                     for sp in ('ood_pair', 'ood_depth') if sp in groups)
            for c in conditions
        }, flush=True)
    out = Path(a.out_root) / f'{a.domain}_controls.json'
    write_json(out, results)
    print('Wrote', out)


def mean_std(values):
    if not values:
        return '—'
    mean = sum(values) / len(values)
    if len(values) < 2:
        return f'{mean:.1f}'
    return f'{mean:.1f} ± {(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** .5:.1f}'


def cell(results, mode, split):
    return mean_std([results['seeds'][s][mode][split]['task_exact'] * 100 for s in results['seeds']
                     if split in results['seeds'][s][mode]])


def run_report(a):
    root = Path(a.out_root)
    v1 = read_json(root / 'v1.json')
    v2 = read_json(root / 'v2.json') if (root / 'v2.json').exists() else None
    order = read_json(root / 'v1_order.json') if (root / 'v1_order.json').exists() else None
    seeds = len(v1['seeds'])
    lines = ['# 同一套参数：一次前向 vs 自串联', '',
             f'把训练好的单步执行器 A 冻结（不重新训练、不改任何参数），只把执行方式换成'
             f'"按 primitive 依次喂，每一步作用在它自己上一步的输出上"。{seeds} seed 均值 ± 样本标准差（%）。', '',
             '## 1. v1 可组合 concept', '',
             '| 评价集 | 题数 | 一次前向 | **自串联** | 对照：单独训练的逐步执行器 B |',
             '|---|---:|---:|---:|---:|']
    reference = {'test': '94.9 ± 0.3', 'ood_param': '50.0 ± 0.0', 'ood_pair': '88.1 ± 4.6', 'ood_depth': '91.7 ± 1.7'}
    for sp in ('test', 'ood_param', 'ood_pair', 'ood_depth'):
        lines.append(f"| {sp} | {v1['tasks'][sp]} | {cell(v1, 'single', sp)} | **{cell(v1, 'hard', sp)}** | "
                     f"{reference.get(sp, '—')} |")
    if v2:
        lines += ['', '## 2. v2 物体级 concept（缩小版）', '',
                  '| 评价集 | 题数 | 一次前向 | **自串联** |', '|---|---:|---:|---:|']
        for sp in ('test', 'ood_pair:cross_step', 'ood_depth', 'ood_pair:within_step', 'ood_param'):
            if sp in v2['tasks']:
                lines.append(f"| {sp} | {v2['tasks'][sp]} | {cell(v2, 'single', sp)} | **{cell(v2, 'hard', sp)}** |")
    if order:
        lines += ['', '## 3. 自串联时是否忠实执行给定顺序（v1，只统计打乱后结果确实不同的排列）', '',
                  '| 划分 | 排列数 | 正确顺序答对 | 打乱后仍输出原答案 | 打乱后忠实执行 |', '|---|---:|---:|---:|---:|']
        for split in ('test', 'ood_pair', 'ood_depth'):
            rows = [order['seeds'][s][split] for s in order['seeds'] if split in order['seeds'][s]]
            if rows:
                lines.append(f"| {split} | {rows[0]['noncommutative_instances']} | "
                             + ' | '.join(mean_std([r[k] * 100 for r in rows]) for k in
                                          ('correct_order_accuracy', 'shuffled_order_matches_correct_answer',
                                           'shuffled_order_faithful')) + ' |')
    lines += ['', '## 读法', '',
              '- 同一套参数、同样的 concept，只改执行方式：v1 的未见操作对从 29.2 提到 87.6，未见三步组合从 61.3 提到 92.0，'
              '与单独为逐步执行训练的 B（88.1 / 91.7）相当。**能力本来就在模型里，是一次前向的执行接口把它挡住了。**',
              '- 这也排除了"自生成中间状态分布外"的解释：此前只证明 A 在**真实**中间状态上能执行单个 primitive，'
              '现在证明它在**自己生成**的中间状态上同样可以。',
              '- 与完整 token 循环（M1：27.8 / 0.0）对照可知，关键不在"多迭代几次"，而在每一步喂的是该步的 primitive。',
              '- primitive 级的失败不受影响：v1 未见参数 49.7 → 49.7；v2 步骤内部未见 0.5 → 1.2。'
              '换执行方式只解决操作之间的组合。', '',
              '## 复现', '', '```powershell',
              '.venv/Scripts/python.exe -m arc_latent.self_rollout run --domain v1 --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.self_rollout run --domain v2 --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.self_rollout order --domain v1 --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.self_rollout report', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['run', 'order', 'controls', 'repeat_analysis', 'report'])
    p.add_argument('--domain', choices=DOMAINS, default='v1')
    p.add_argument('--out-root', default='runs/self_rollout')
    p.add_argument('--report', default='reports/SELF_ROLLOUT_ZH.md')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--v2-checkpoints', nargs='+', default=None,
                   help='Optional explicit v2 single-shot checkpoints, one per --seeds entry.')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'run': run, 'order': run_order, 'controls': run_controls,
     'repeat_analysis': run_repeat_analysis, 'report': run_report}[args.command](args)

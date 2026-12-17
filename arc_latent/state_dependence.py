"""Does OOD composition fail exactly when the second primitive must re-read an updated state?

Evaluation only, on ``data/synthetic_concepts_v1_state``. Every held-out pair is unseen during training;
the pairs are labelled by whether executing the two primitives in the reverse order changes the result
(``prepare_state_dependence``). The core contrast holds the primitives, parameters and training exposure
fixed and varies only that label, so a gap between the two classes isolates state dependence.

Three executors trained on the same data are compared: single-shot (A, one forward from the whole concept
token), primitive-sequence one-shot (M2, ordered primitive tokens but still one forward) and shared stepwise
(B, one forward per primitive). Every prediction is matched against the programs the model could have run
instead - most importantly the swapped-order program, which is what an executor produces when it applies both
primitives in the original frame instead of re-reading the intermediate grid.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .data import canvas, read_json, write_json
from .stepwise_executor import (build_steps, evaluate, limited, load_executors, load_split_data, pool_records,
                                predict, program_in_order, query_items, task_level_records)

VARIANTS = {'single_shot': 'single', 'sequence_oneshot': 'sequence', 'stepwise_final': 'hard'}
LABELS = {'single_shot': '单步：完整 token，一次前向', 'sequence_oneshot': 'primitive 序列，一次前向',
          'stepwise_final': '按 primitive 逐步执行'}
STRATA = ('core|dependent', 'core|independent', 'family|dependent', 'family|independent')
HEAD = {'core|dependent': '核心对照：顺序重要', 'core|independent': '核心对照：顺序不重要',
        'family|dependent': '族级：顺序重要', 'family|independent': '族级：顺序不重要'}
ALTERNATIVES = ('gold', 'swapped_order', 'first_primitive_only', 'second_primitive_only', 'input_unchanged')


def stratum(annotation):
    """core = the matched reflect+translate contrast, family = the other held pairs."""
    if annotation['state_dependence'] is None:
        return None
    return f"{'core' if annotation['core_contrast'] else 'family'}|{annotation['state_dependence']}"


def executor_path(out_root, variant, seed):
    return Path(out_root) / f'{variant}_seed{seed}' / 'executor.pt'


def alternative_grids(data, tid, row, side):
    """Canvases the model may have produced: the gold program, the swapped order, either primitive alone."""
    item = data[tid]
    steps = item['steps']
    grids = {'gold': item['query'][-1], 'input_unchanged': item['query'][0],
             'first_primitive_only': item['query'][1]}
    x0 = row['test'][0]['input']
    for name, order in (('swapped_order', steps[::-1]), ('second_primitive_only', steps[1:])):
        try:
            grids[name] = canvas(program_in_order(x0, order).tolist(), side)
        except (ValueError, IndexError):
            continue
    return grids


def classify_predictions(preds, data, by_id, side):
    """Per task: which candidate program the prediction matches (first match in ALTERNATIVES order)."""
    labels = {}
    for tid, pred in preds.items():
        grids = alternative_grids(data, tid, by_id[tid], side)
        labels[tid] = next((name for name in ALTERNATIVES
                            if name in grids and torch.equal(pred, grids[name])), 'other')
    return labels


def run_analyze(a):
    device = torch.device(a.device)
    annotations, rows, ids, parts = load_split_data(a)
    by_id = {r['task_id']: r for r in rows}
    splits = ('test', 'ood_pair', 'ood_depth')
    eval_ids = {sp: limited(parts[sp], a) for sp in splits}
    data = build_steps([by_id[t] for sp in splits for t in eval_ids[sp]], annotations, a.side)
    pair_ids = eval_ids['ood_pair']
    groups = defaultdict(list)
    for tid in pair_ids:
        key = stratum(annotations[tid])
        if key:
            groups[key].append(tid)

    results = {'strata': {k: len(v) for k, v in sorted(groups.items())}, 'seeds': {}}
    per_seed_records = []
    for seed in a.seeds:
        executors = {v: load_executors(executor_path(a.out_root, v, seed), device) for v in VARIANTS}
        seed_out = {}
        for variant, mode in VARIANTS.items():
            entry = {'overall': {}, 'by_stratum': {}, 'errors': {}}
            pair_correct = {}
            for sp in splits:
                correct, _, _ = evaluate(executors[variant], query_items(data, eval_ids[sp]), device, mode)
                entry['overall'][sp] = sum(correct.values()) / max(len(correct), 1)
                if sp == 'ood_pair':
                    pair_correct = correct
            preds = predict(executors[variant], query_items(data, pair_ids), device, mode)
            labels = classify_predictions(preds, data, by_id, a.side)
            for key, tids in groups.items():
                entry['by_stratum'][key] = {'tasks': len(tids),
                                            'task_exact': sum(pair_correct[t] for t in tids) / len(tids)}
                entry['errors'][key] = dict(Counter(labels[t] for t in tids))
            seed_out[variant] = entry
            print(seed, variant, {k: round(v['task_exact'], 3) for k, v in sorted(entry['by_stratum'].items())},
                  flush=True)
        records = task_level_records(executors['single_shot'], executors['stepwise_final'], data, pair_ids, device)
        for tid, record in records.items():
            record['stratum'] = stratum(annotations[tid])
        per_seed_records.append(records)
        results['seeds'][str(seed)] = seed_out
    results['records'] = {str(s): r for s, r in zip(a.seeds, per_seed_records)}
    results['local_competence'] = pool_records(per_seed_records, 'stratum')
    out = Path(a.out_root) / 'controls'
    write_json(out / 'state_dependence.json', results)
    print('Wrote', out / 'state_dependence.json')


def mean_std(values):
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.
    return mean, (sum((v - mean) ** 2 for v in values) / (n - 1)) ** .5


def cell(results, variant, key):
    values = [results['seeds'][s][variant]['by_stratum'][key]['task_exact'] * 100 for s in results['seeds']]
    mean, std = mean_std(values)
    return f'{mean:.1f} ± {std:.1f}'


def run_report(a):
    results = read_json(Path(a.out_root) / 'controls' / 'state_dependence.json')
    provenance = read_json(Path(a.visual).with_name('provenance.json'))
    seeds = len(results['seeds'])
    strata = [k for k in STRATA if k in results['strata']]
    counts = results['strata']
    lines = [
        '# 状态依赖对照：未见组合什么时候会失败？', '',
        f'数据 `{a.visual}`，精确 concept 输入，{seeds} seed 均值 ± 样本标准差（%）。'
        '所有留出操作对都没有在训练中出现过。',
        '核心对照是 reflect+translate：两类用同样的反射轴、同样的平移方向和格数，'
        '唯一差别是第二步要不要读取第一步产生的新状态。', '',
        '## 1. 未见组合的整题正确率', '',
        '| 方法 | ' + ' | '.join(HEAD[k] for k in strata) + ' | test（已见组合） |',
        '|---|' + '---:|' * (len(strata) + 1)]
    for variant in VARIANTS:
        overall = [results['seeds'][s][variant]['overall']['test'] * 100 for s in results['seeds']]
        mean, std = mean_std(overall)
        lines.append(f'| {LABELS[variant]} | ' + ' | '.join(cell(results, variant, k) for k in strata)
                     + f' | {mean:.1f} ± {std:.1f} |')
    lines += ['', '题数：' + '，'.join(f'{HEAD[k]} {counts[k]}' for k in strata) + '。', '',
              '## 2. 两类的 primitive 难度是否一致', '',
              f'局部能力 = 单步执行器在真实中间输入上把每个 primitive 单独执行都对的比例（{seeds} seed 合计）。', '',
              '| 分层 | 题数（×seed） | 单步局部能力 | 单步整题 | composition gap | 逐步整题 |',
              '|---|---:|---:|---:|---:|---:|']
    for key in strata:
        r = results['local_competence'].get(key)
        if r:
            lines.append(f"| {HEAD[key]} | {r['n']} | {r['A_local_all']:.1%} | {r['A_full']:.1%} | "
                         f"{r['composition_gap'] * 100:.1f} | {r['B_full']:.1%} |")
    lines += ['', '## 3. 错误归因：模型实际执行了哪个程序', '',
              f'把预测与几个候选程序逐一比对（{seeds} seed 合计，占该分层题数的比例）。'
              '"交换顺序"= 把两个 primitive 按相反顺序执行的结果，也就是在原坐标系里各做各的。', '',
              '| 方法 | 分层 | 正确 | 交换顺序 | 只做第一步 | 只做第二步 | 原样输出 | 其他 |',
              '|---|---|' + '---:|' * (len(ALTERNATIVES) + 1)]
    for variant in VARIANTS:
        for key in strata:
            total = Counter()
            for s in results['seeds']:
                total.update(results['seeds'][s][variant]['errors'][key])
            n = max(sum(total.values()), 1)
            lines.append(f'| {LABELS[variant]} | {HEAD[key]} | '
                         + ' | '.join(f'{total.get(name, 0) / n:.1%}' for name in ALTERNATIVES)
                         + f" | {total.get('other', 0) / n:.1%} |")
    core = provenance.get('core_contrast', {})
    dependence = provenance.get('state_dependence', {})
    lines += ['', '## 4. 数据', '',
              f"留出操作对：{'、'.join(provenance.get('held_pairs', []))}。",
              f"核心对照向量数：{core.get('vectors')}；题数：{core.get('tasks')}。匹配项：{core.get('matched_on')}。",
              f"顺序依赖的判定：{dependence.get('definition')}（{dependence.get('measured_on')}）。", '',
              '## 复现', '', '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.prepare_state_dependence --out {Path(a.visual).parent}',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor train --variant single_shot '
              f'--visual {a.visual} --annotations {a.annotations} --out-root {a.out_root} --seed 0',
              '.venv/Scripts/python.exe -m arc_latent.state_dependence analyze --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.state_dependence report --seeds 0 1 2', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['analyze', 'report'])
    p.add_argument('--visual', default='data/synthetic_concepts_v1_state/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1_state/annotations.json')
    p.add_argument('--out-root', default='runs/state_dependence')
    p.add_argument('--report', default='reports/STATE_DEPENDENCE_ZH.md')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--max-tasks-per-split', type=int, default=0)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'analyze': run_analyze, 'report': run_report}[args.command](args)

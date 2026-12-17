"""Can unseen translation parameters be executed by expanding a translation into unit moves?

v1 holds out four translations (right 3, left 2, up 3, down 2). Every one of the 48 ood_param tasks built from
them fails for every executor, although each direction and each amount occurs in training. The stepwise
executor splits a rule into operations, but "shift right by 3" is still one operation.

Evaluation only, with the frozen shared stepwise executors (no retraining):

- step 0, diagnosis: what the executor outputs on the 48 tasks - a seen amount in the right direction, the
  right amount in another direction, the unchanged input, or something else (plus the nearest such program);
- step 1, three ways of executing every translation step, everything else unchanged:
  ``direct``       one executor call with the translation token (the current method);
  ``unit``         the same-direction one-cell move, called ``amount`` times;
  ``rotate_unit``  rotate the unpadded grid so the direction becomes "up", call the one-cell up move
                   ``amount`` times, rotate back.

In v1 a translation fills with black and drops what leaves the grid, so both expansions equal the direct
translation exactly (tests check this with the program in place of the network). The rotation and the unit
expansion are structure supplied by hand; nothing here is learned.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import stepwise_executor as se
from .concept_rule_token import SPLITS, load_rows
from .data import PAD, canvas, read_json, write_json
from .prepare_concept_synthetic import INDEX, _geometric

SIDE = 14
ARMS = ('direct', 'unit', 'rotate_unit')
DIRECTION = INDEX['translate_direction']
AMOUNT = INDEX['translate_amount']
UP = 3
# np.rot90(grid, q) turns counter-clockwise q times; these q map each direction onto "up".
QUARTER_TURNS = {3: 0, 2: 1, 4: 2, 1: 3}
DIRECTION_NAMES = {1: 'left', 2: 'right', 3: 'up', 4: 'down'}


def is_translation(step):
    return step[DIRECTION] != 0


def unit_step(direction):
    vec = [0] * 9
    vec[DIRECTION], vec[AMOUNT] = direction, 1
    return tuple(vec)


def valid_shape(grid):
    """(height, width) of the stored grid inside a padded canvas."""
    keep = grid != PAD
    return int(keep.any(1).sum()), int(keep.any(0).sum())


def run_batch(step_fn, x, step_lists, arm):
    """Execute equal-length step lists; ``step_fn(canvases, steps) -> canvases`` performs one primitive."""
    for k in range(len(step_lists[0])):
        steps = [sl[k] for sl in step_lists]
        moved = [i for i, s in enumerate(steps) if arm != 'direct' and is_translation(s)]
        plain = [i for i in range(len(steps)) if i not in set(moved)]
        new = x.clone()
        if plain:
            new[plain] = step_fn(x[plain], [steps[i] for i in plain])
        if moved:
            new[moved] = expand_translation(step_fn, x[moved], [steps[i] for i in moved], arm)
        x = new
    return x


def expand_translation(step_fn, x, steps, arm):
    amounts = [s[AMOUNT] for s in steps]
    if arm == 'unit':
        units = [unit_step(s[DIRECTION]) for s in steps]
        cur = x
    else:
        shapes, turned = [], []
        for grid, step in zip(x.cpu(), steps):
            h, w = valid_shape(grid)
            rotated = np.rot90(grid[:h, :w].numpy(), QUARTER_TURNS[step[DIRECTION]])
            shapes.append(rotated.shape)
            turned.append(canvas(rotated.tolist(), SIDE))
        cur = torch.stack(turned).to(x.device)
        units = [unit_step(UP)] * len(steps)
    for repeat in range(max(amounts)):
        active = [i for i, a in enumerate(amounts) if a > repeat]
        cur = cur.clone()
        cur[active] = step_fn(cur[active], [units[i] for i in active])
    if arm == 'unit':
        return cur
    back = []
    for grid, step, (h, w) in zip(cur.cpu(), steps, shapes):
        restored = np.rot90(grid[:h, :w].numpy(), -QUARTER_TURNS[step[DIRECTION]])
        back.append(canvas(restored.tolist(), SIDE))
    return torch.stack(back).to(x.device)


def program_step_fn(canvases, steps):
    """The exact program as a step function (used by the tests and as a sanity check)."""
    out = []
    for grid, step in zip(canvases, steps):
        h, w = valid_shape(grid)
        out.append(canvas(se.apply_concepts(grid[:h, :w].numpy(), step).tolist(), SIDE))
    return torch.stack(out).to(canvases.device)


def neural_step_fn(executors, device):
    return lambda canvases, steps: se.apply_step(executors, canvases, steps, 'hard', device).argmax(1)


@torch.no_grad()
def evaluate_arm(step_fn, data, tids, arm, device, batch=256):
    """Final predictions per task, grouped and chunked exactly like ``stepwise_executor.evaluate``."""
    groups = defaultdict(list)
    for t in tids:
        groups[len(data[t]['steps'])].append(t)
    preds = {}
    for k, group in groups.items():
        for start in range(0, len(group), batch):
            chunk = group[start:start + batch]
            x = torch.stack([data[t]['query'][0] for t in chunk]).to(device)
            if k == 0:
                out = x
            else:
                out = run_batch(step_fn, x, [data[t]['steps'] for t in chunk], arm)
            preds.update(zip(chunk, out.cpu()))
    return preds


def translation_candidates(grid):
    """Every translation of the raw query input (and the unchanged input) as padded canvases."""
    x = np.asarray(grid)
    out = {'unchanged': canvas(x.tolist(), SIDE)}
    for d in range(1, 5):
        for k in range(1, 4):
            out[(d, k)] = canvas(_geometric(x, 0, 0, d, k).tolist(), SIDE)
    return out


def diagnose(pred, row, step):
    """Which translation program the prediction equals, else the nearest one by cell agreement."""
    d, k = step[DIRECTION], step[AMOUNT]
    candidates = translation_candidates(row['test'][0]['input'])

    def label(key):
        if key == 'unchanged':
            return 'unchanged'
        cd, ck = key
        if (cd, ck) == (d, k):
            return 'gold'
        if cd == d:
            return f'same direction, {ck} cell(s)'
        return f'other direction ({DIRECTION_NAMES[cd]}), {"same" if ck == k else "other"} amount'

    for key, grid in candidates.items():
        if torch.equal(pred, grid):
            return {'exact': label(key), 'nearest': label(key), 'nearest_cells': 1.}
    scores = {key: float((pred == grid).float().mean()) for key, grid in candidates.items()}
    best = max(scores, key=scores.get)
    return {'exact': 'other', 'nearest': label(best), 'nearest_cells': scores[best]}


def run(a):
    device = torch.device(a.device)
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    by_id = {r['task_id']: r for r in rows}
    parts = {s: [r['task_id'] for r in rows if r['split'] == s] for s in SPLITS}
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    data = se.build_steps([by_id[t] for s in splits for t in parts[s]], annotations, SIDE)
    with_translation = lambda t: any(is_translation(s) for s in data[t]['steps'])
    subsets = {
        'ood_param_translation': [t for t in parts['ood_param'] if with_translation(t)],
        'ood_param_recolor': [t for t in parts['ood_param'] if not with_translation(t)],
        **{f'{s}_with_translation': [t for t in parts[s] if with_translation(t)] for s in ('test', 'ood_pair', 'ood_depth')},
        **{s: parts[s] for s in splits}}

    results = {'subsets': {k: len(v) for k, v in subsets.items()}, 'seeds': {}}
    for seed in a.seeds:
        path = Path(a.out_root) / f'stepwise_final_seed{seed}'
        executors = se.load_executors(path / 'executor.pt', device)
        stored = read_json(path / 'results.json')
        step_fn = neural_step_fn(executors, device)
        seed_out = {'arms': {}, 'reproduces_stored_hard_results': {}, 'diagnosis': {}, 'unit_move_on_gold_input': {}}
        preds = {}
        for arm in ARMS:
            preds[arm] = {}
            for s in splits:
                preds[arm].update(evaluate_arm(step_fn, data, parts[s], arm, device))
            correct = {t: bool(torch.equal(preds[arm][t], data[t]['query'][-1])) for t in preds[arm]}
            seed_out['arms'][arm] = {name: {'correct': sum(correct[t] for t in tids), 'tasks': len(tids)}
                                     for name, tids in subsets.items()}
            if arm == 'direct':
                seed_out['reproduces_stored_hard_results'] = {
                    s: seed_out['arms'][arm][s]['correct'] == stored[s]['hard']['correct'] for s in splits}
        for t in subsets['ood_param_translation']:
            step = data[t]['steps'][0]
            report = diagnose(preds['direct'][t], by_id[t], step)
            key = f"{DIRECTION_NAMES[step[DIRECTION]]} {step[AMOUNT]}"
            seed_out['diagnosis'].setdefault(key, []).append(report)
        # How reliable is a single one-cell move when its input is the gold state?
        unit_hits = Counter()
        for t in subsets['test_with_translation'] + subsets['ood_pair_with_translation'] + subsets['ood_depth_with_translation']:
            for position, step in enumerate(data[t]['steps']):
                if not is_translation(step):
                    continue
                gold_in = data[t]['query'][position][None].to(device)
                h, w = valid_shape(data[t]['query'][position])
                program = canvas(se.apply_concepts(data[t]['query'][position][:h, :w].numpy(),
                                                   unit_step(step[DIRECTION])).tolist(), SIDE)
                pred = step_fn(gold_in, [unit_step(step[DIRECTION])])[0].cpu()
                name = DIRECTION_NAMES[step[DIRECTION]]
                unit_hits[f'{name}|correct'] += int(torch.equal(pred, program))
                unit_hits[f'{name}|total'] += 1
        seed_out['unit_move_on_gold_input'] = {
            d: {'correct': unit_hits[f'{d}|correct'], 'total': unit_hits[f'{d}|total']}
            for d in DIRECTION_NAMES.values() if unit_hits[f'{d}|total']}
        results['seeds'][str(seed)] = seed_out
        print(seed, {arm: seed_out['arms'][arm]['ood_param_translation']['correct'] for arm in ARMS},
              'reproduces', seed_out['reproduces_stored_hard_results'], flush=True)
    out = Path(a.out_root) / 'controls' / 'unit_translation.json'
    write_json(out, results)
    print('Wrote', out)


def pct(entries, key='correct', total='tasks'):
    c = sum(e[key] for e in entries)
    n = sum(e[total] for e in entries)
    return f'{c}/{n}（{c / max(n, 1):.1%}）'


def run_report(a):
    results = read_json(Path(a.out_root) / 'controls' / 'unit_translation.json')
    seeds = list(results['seeds'])
    labels = {'direct': '现有：一次执行整段平移', 'unit': '单位移动：同方向移 1 格 × 格数',
              'rotate_unit': '旋转 + 单位移动：转到"上" → 上移 1 格 × 格数 → 转回'}
    rows = [('ood_param_translation', 'ood_param：留出的平移（48 题）'),
            ('ood_param_recolor', 'ood_param：留出的换色（48 题，不受影响）'),
            ('test_with_translation', 'test 中含平移的题'),
            ('ood_pair_with_translation', 'ood_pair 中含平移的题'),
            ('ood_depth_with_translation', 'ood_depth 中含平移的题')]
    lines = ['# 平移展开：旋转 + 单位移动（冻结的 v1 逐步执行器，只做推理）', '',
             f'{len(seeds)} 个 seed 合计（题数 × seed）。不重新训练；旋转是精确的数组操作，格数展开由人给定。', '',
             '## 1. 三种执行方式', '',
             '| 评价集 | ' + ' | '.join(labels[a_] for a_ in ARMS) + ' |', '|---|' + '---:|' * len(ARMS)]
    for key, name in rows:
        lines.append(f'| {name} | ' + ' | '.join(pct([results['seeds'][s]['arms'][arm][key] for s in seeds])
                                               for arm in ARMS) + ' |')
    reproduced = all(all(v.values()) for v in (results['seeds'][s]['reproduces_stored_hard_results'] for s in seeds))
    lines += ['', f"“现有”一栏与已存的硬串联结果逐 split 一致：{'是' if reproduced else '否'}。", '',
              '## 2. 错误诊断：现有执行器在 48 道留出平移题上输出了什么', '',
              '先看输出是否恰好等于某个平移程序；不等于时，给出逐格最接近的那个程序及其逐格一致率。', '',
              '| 留出组合 | 恰好等于 | 最接近 | 与最接近程序的平均逐格一致率 |', '|---|---|---|---:|']
    pooled = defaultdict(list)
    for s in seeds:
        for key, reports in results['seeds'][s]['diagnosis'].items():
            pooled[key] += reports
    for key in sorted(pooled):
        reports = pooled[key]
        exact = Counter(r['exact'] for r in reports)
        nearest = Counter(r['nearest'] for r in reports)
        fmt = lambda c: '；'.join(f'{k} {v}' for k, v in c.most_common())
        lines.append(f'| {key} | {fmt(exact)} | {fmt(nearest)} | '
                     f'{sum(r["nearest_cells"] for r in reports) / len(reports):.1%} |')
    lines += ['', '## 3. 单位移动本身是否可靠（输入为真实中间网格）', '', '| 方向 | 移 1 格正确 |', '|---|---:|']
    for d in DIRECTION_NAMES.values():
        entries = [results['seeds'][s]['unit_move_on_gold_input'].get(d) for s in seeds]
        entries = [e for e in entries if e]
        if entries:
            lines.append(f'| {d} | {pct(entries, "correct", "total")} |')
    lines += ['', '## 复现', '', '```powershell',
              '.venv/Scripts/python.exe -m arc_latent.unit_translation run --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.unit_translation report --seeds 0 1 2', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['run', 'report'])
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--out-root', default='runs/stepwise_executor')
    p.add_argument('--report', default='reports/UNIT_TRANSLATION_ZH.md')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'run': run, 'report': run_report}[args.command](args)

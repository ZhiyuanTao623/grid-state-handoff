"""Mean ± std across seeds for the concept-token, VARC and continuous-baseline runs."""
import argparse
from pathlib import Path

import numpy as np

from .data import read_json, write_json

SPLITS = ('test', 'ood_param', 'ood_pair', 'ood_depth')
CONCEPT = (('精确concept', 'formal'), ('标准文本→concept（第一描述）', 'text_concept_first'),
           ('标准文本→concept（改写）', 'text_concept_paraphrase'), ('视觉→concept', 'visual_concept'),
           ('文本MSE→连续token', 'text_regression_first'), ('视觉MSE+执行→连续token', 'visual_token'),
           ('错误concept向量', 'wrong_vector'))
VARC = (('VARC＋TTT（top-1）', 'varc_ttt'), ('VARC＋TTT（pass@2）', 'varc_ttt_pass2'),
        ('VARC无TTT（零token）', 'varc_no_ttt_zero'))
CONTINUOUS = (('文本Cosine（第一描述）', 'text:cosine:first'),
              ('文本MSE+Cos+执行（第一描述）', 'text:mse_cos_exec:first'),
              ('文本InfoNCE吸附（第一描述）', 'text:infonce:first'),
              ('视觉MSE', 'visual:mse:demos'), ('视觉Cosine', 'visual:cosine:demos'),
              ('视觉MSE+Cos+执行', 'visual:mse_cos_exec:demos'), ('视觉InfoNCE吸附', 'visual:infonce:demos'))


def collect(runs, lookup):
    values = {}
    for run in runs:
        path = Path(run) / 'results.json'
        if not path.exists():
            continue
        results = read_json(path)
        for label, key in lookup:
            for split in SPLITS:
                entry = results.get(split, {}).get(key) or results.get(f'{key}|{split}')
                if entry:
                    values.setdefault((label, split), []).append(entry['task_exact'])
    return values


def fmt(xs):
    if not xs:
        return '—'
    arr = np.array(xs) * 100
    return f'{arr.mean():.1f} ± {arr.std(ddof=1) if len(arr) > 1 else 0:.1f} (n={len(arr)})'


def main(a):
    groups = [('我们的concept路线', CONCEPT, a.concept_runs), ('VARC', VARC, a.varc_runs),
              ('更强的连续token基线', CONTINUOUS, a.continuous_runs)]
    lines = ['# 多seed汇总（整题成功率 %，均值 ± 样本标准差）', '',
             '每个seed重新训练执行器与入口；数据集与额外视觉训练任务固定。VARC的seed改变离线训练与TTT的随机性。', '']
    payload = {}
    for title, lookup, runs in groups:
        values = collect(runs, lookup)
        lines += [f'## {title}', '', '运行：' + '、'.join(f'`{r}`' for r in runs if (Path(r) / 'results.json').exists()), '',
                  '| 方法 | ' + ' | '.join(SPLITS) + ' |', '|---|' + '---:|' * len(SPLITS)]
        for label, _ in lookup:
            if any((label, sp) in values for sp in SPLITS):
                lines.append(f'| {label} | ' + ' | '.join(fmt(values.get((label, sp))) for sp in SPLITS) + ' |')
        lines.append('')
        payload[title] = {f'{label}|{sp}': v for (label, sp), v in values.items()}
    write_json(Path(a.out), payload)
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--concept-runs', nargs='+', default=[
        'runs/concept_rule_token_512_l4_extra20k', 'runs/concept_rule_token_512_l4_extra20k_seed1',
        'runs/concept_rule_token_512_l4_extra20k_seed2'])
    p.add_argument('--varc-runs', nargs='+', default=[
        'runs/varc_concept_baseline_512', 'runs/varc_concept_baseline_512_seed1',
        'runs/varc_concept_baseline_512_seed2'])
    p.add_argument('--continuous-runs', nargs='+', default=[
        'runs/continuous_token_baseline_512', 'runs/continuous_token_baseline_512_seed1',
        'runs/continuous_token_baseline_512_seed2'])
    p.add_argument('--out', default='runs/seed_summary/summary.json')
    p.add_argument('--report', default='reports/SEED_SUMMARY_ZH.md')
    main(p.parse_args())

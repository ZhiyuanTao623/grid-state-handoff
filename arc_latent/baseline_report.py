"""One table comparing the external-method baselines with our concept-driven executors on the v1 data.

Every row is read from a stored ``results.json``; nothing is transcribed by hand. The two columns that carry
the argument are whether the method is *given* the primitives and whether it *executes* them one at a time:

- MLC / Compositional-ARC style: infers the transformation from demonstrations, executes in one pass;
- generic visual scratchpad: given the whole concept and the number of steps, produces that many
  intermediate grids, but is never told which primitive a step should perform;
- ExeDec style: predicts the next primitive itself and executes it with the frozen stepwise executor.

The MLC models are reported at the better of the two learning rates that were run (section 3 lists both), so
the baseline is not penalised for an optimisation setting that happened to suit our own models.
"""
import argparse
from pathlib import Path

from .data import read_json

SPLITS = ('test', 'ood_param', 'ood_pair', 'ood_depth')
TUNED = 'runs/mlc_baseline_tuned'
BASE = 'runs/mlc_baseline'
DECOMPOSER = ('runs/learned_decomposition_long', 'runs/learned_decomposition')


def fmt_lr(lr):
    """3e-4 rather than 0.0003."""
    mantissa, exponent = f'{lr:.0e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


def seeded(template, seeds):
    return [template.format(seed=s) for s in seeds]


def concept_runs(seeds):
    """The single-shot concept executor lives in two run families (seed 0 vs the extra seeds)."""
    return ['runs/representation_controls/onehot_seed0' if s == 0
            else f'runs/concept_rule_token_512_l4_extra20k_seed{s}' for s in seeds]


def mlc_runs(architecture):
    """The learning rate is chosen on validation loss (never on the evaluation splits)."""
    options = []
    for root in (TUNED, BASE):
        paths = [p for p in seeded(root + '/mlc_' + architecture + '_seed{seed}', [0, 1, 2])
                 if (Path(p) / 'results.json').exists()]
        if not paths:
            continue
        protocols = [read_json(Path(p) / 'protocol.json') for p in paths]
        val = sum(x['best_val_loss'] for x in protocols) / len(protocols)
        options.append((len(paths), -val, fmt_lr(protocols[0]['args']['lr']), paths))
    if not options:
        return [], ''
    seeds, _, lr, paths = max(options)
    return paths, lr


def decomposer_run():
    for root in DECOMPOSER:
        if Path(f'{root}/decomposer_seed0/results.json').exists():
            return [f'{root}/decomposer_seed0']
    return []


def mlc_row(architecture):
    paths, lr = mlc_runs(architecture)
    return paths, ('task_exact',), lr


def rows():
    return [
        ('VARC + 逐题 TTT', '否', '否', seeded('runs/varc_concept_baseline_512{seed}', ['', '_seed1', '_seed2']),
         ('varc_ttt', 'task_exact')),
        ('MLC 风格：示例 → 单 token（架构匹配，lr {lr}）', '否，从示例推断', '否', *mlc_row('token')),
        ('MLC 风格：示例 → cross-attention（无瓶颈，lr {lr}）', '否，从示例推断', '否', *mlc_row('crossattn')),
        ('generic visual scratchpad（K 步，无 primitive 边界）', '只给完整 concept 和步数', '是',
         seeded('runs/stepwise_executor/scratchpad_latent_seed{seed}', [0, 1, 2]), ('soft', 'task_exact')),
        ('完整 token 循环 K 次（M1）', '只给完整 concept', '是（无步的身份）',
         seeded('runs/stepwise_executor/recurrent_whole_seed{seed}', [0, 1, 2]), ('soft', 'task_exact')),
        ('单步：完整 concept token', '是', '否', concept_runs([0, 1, 2]), ('__concept__', 'task_exact')),
        ('primitive 序列，一次前向（M2）', '是', '否',
         seeded('runs/stepwise_executor/sequence_oneshot_seed{seed}', [0, 1, 2]), ('sequence', 'task_exact')),
        ('**按 primitive 逐步执行**', '**是**', '**是**',
         seeded('runs/stepwise_executor/stepwise_final_seed{seed}', [0, 1, 2]), ('hard', 'task_exact')),
        ('learned decomposition：逐步预测 primitive（ExeDec 风格）', '否，模型预测', '是',
         decomposer_run(), ('learned_decomposition', 'task_exact')),
    ]


def dig(entry, accessor):
    for key in accessor:
        if key == '__concept__':
            key = 'exact' if 'exact' in entry else 'formal'
        entry = entry[key]
    return entry


def values(paths, accessor, split):
    out = []
    for path in paths:
        results = Path(path) / 'results.json'
        if results.exists():
            out.append(dig(read_json(results)[split], accessor) * 100)
    return out


def mean_std(v):
    if not v:
        return '—'
    mean = sum(v) / len(v)
    if len(v) < 2:
        return f'{mean:.1f}'
    std = (sum((x - mean) ** 2 for x in v) / (len(v) - 1)) ** .5
    return f'{mean:.1f} ± {std:.1f}'


def frontend_row():
    """The already-trained whole-program alternative: predict the concept vector, then execute stepwise."""
    path = Path('runs/stepwise_executor/controls/frontends.json')
    if not path.exists():
        return []
    results = read_json(path)
    cells, vector = [], []
    for split in SPLITS:
        entry = [results[s]['visual_concept']['stepwise_hard'].get(split) for s in results]
        cells.append(mean_std([e['task_exact'] * 100 for e in entry if e]))
        vector.append(mean_std([results[s]['visual_concept']['vector_exact'].get(split, 0) * 100
                                for s in results]))
    return [f'| learned decomposition：一次预测整个 concept 向量 | 否，模型预测 | 是 | '
            + ' | '.join(cells) + f' | {len(results)} |'], vector


def lr_table():
    lines = ['', '## 3. MLC 模型的学习率', '',
             'lr 3e-4（与我们的模型一致）时，单 token 版本的验证损失停在 0.72–0.93；换成 1e-4 后降到 0.17。'
             '主表用每个架构更好的那个设置。', '',
             '| 架构 | 学习率 | test | ood_param | ood_pair | ood_depth | seed |', '|---|---|---:|---:|---:|---:|---:|']
    for architecture in ('token', 'crossattn'):
        for root, lr in ((BASE, '3e-4'), (TUNED, '1e-4')):
            paths = seeded(root + '/mlc_' + architecture + '_seed{seed}', [0, 1, 2])
            cells = [mean_std(values(paths, ('task_exact',), split)) for split in SPLITS]
            count = len(values(paths, ('task_exact',), 'test'))
            if count:
                lines.append(f'| {architecture} | {lr} | ' + ' | '.join(cells) + f' | {count} |')
    return lines


def decomposition_table():
    run = decomposer_run()
    if not run:
        return []
    results = read_json(Path(run[0]) / 'results.json')
    lines = ['', '## 2. learned decomposition：分解错误 vs 执行错误（seed 0）', '',
             '同一个冻结的逐步执行器，分别喂模型预测的 primitive 序列和真实序列。'
             '"词表内" = 真实程序的每个 primitive 都在训练分解里出现过。', '',
             '| 划分 | 预测分解整题 | oracle 分解整题 | 分解序列完全正确 | 真实程序在词表内 |',
             '|---|---:|---:|---:|---:|']
    for split in SPLITS:
        entry = results[split]
        lines.append(f'| {split} | {entry["learned_decomposition"]["task_exact"]:.1%} | '
                     f'{entry["oracle_decomposition"]["task_exact"]:.1%} | {entry["decomposition_exact"]:.1%} | '
                     f'{entry["gold_program_in_train_vocabulary"]:.1%} |')
    lines += ['', '- **执行不是瓶颈，识别才是**：同一个执行器喂真实序列是 94.8 / 91.7 / 93.3，'
                  '喂预测序列在未见组合上是 0。',
              '- ood_param 的留出参数（右移 3、左移 2、上移 3、下移 2）从未在训练中出现，'
              '因此不在分解词表里，预测分解在这一列注定为 0，这是 learned decomposition 的结构性限制。',
              '- 逐步预测 primitive 在已见组合上也只有 36% 的序列完全正确，'
              '比一次预测整个 concept 向量的视觉前端（test 60.3%）更弱；两者在未见组合上都失效。']
    return lines


def run_report(a):
    lines = ['# 外部方法 baseline：MLC / Visual Scratchpads / ExeDec', '',
             '全部在 `data/synthetic_concepts_v1` 上训练和评价，整题精确正确率（%），'
             '除注明外为 3 seed 均值 ± 样本标准差。所有方法都是一次前向、不做逐题 TTT（VARC 行除外）。', '',
             '## 1. 主表', '',
             '| 方法 | 显式给出 primitive | 显式执行中间状态 | test | ood_param | ood_pair | ood_depth | seed |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for label, spec, intermediate, paths, accessor, *extra in rows():
        label = label.format(lr=extra[0]) if extra else label
        cells, count = [], 0
        for split in SPLITS:
            v = values(paths, accessor, split)
            count = max(count, len(v))
            cells.append(mean_std(v))
        if count:
            lines.append(f'| {label} | {spec} | {intermediate} | ' + ' | '.join(cells) + f' | {count} |')
    frontend = frontend_row()
    if frontend:
        lines += frontend[0]
    lines += ['', '读法：',
              '- **从示例推断变换（MLC 风格）在已见组合上可用，在未见组合上塌掉**；'
              '给出精确 concept 能把未见组合从接近 0 提到 29.2 / 61.3；按 primitive 逐步执行再提到 88.1 / 91.7。',
              '- **光有中间视觉状态不够**：generic visual scratchpad 产生同样多的中间网格、还知道步的身份，'
              '但每步不与 primitive 对齐，未见组合只有 27.5 / 0.0，与完整 token 循环（M1）几乎一样。'
              '收益来自每一步与语义 primitive 边界对齐。',
              '- **执行已经解决，瓶颈在识别**：分解由模型预测时，未见组合回到 0。']
    lines += decomposition_table()
    lines += lr_table()
    lines += ['', '## 复现', '', '```powershell',
              '.venv/Scripts/python.exe -m arc_latent.mlc_baseline --architecture token --seed 0 --lr 1e-4 '
              '--out-root runs/mlc_baseline_tuned',
              '.venv/Scripts/python.exe -m arc_latent.mlc_baseline --architecture crossattn --seed 0 --lr 1e-4 '
              '--out-root runs/mlc_baseline_tuned',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor train --variant scratchpad_latent --seed 0',
              '.venv/Scripts/python.exe -m arc_latent.learned_decomposition --seed 0 --steps 20000 '
              '--extra-limit 20000 --out-root runs/learned_decomposition_long',
              '.venv/Scripts/python.exe -m arc_latent.baseline_report', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', default='reports/EXTERNAL_BASELINES_ZH.md')
    return p


if __name__ == '__main__':
    run_report(parser().parse_args())

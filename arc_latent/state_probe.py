"""Is the intermediate visual state actually built inside the executor?

Linear probes on frozen executors trained by ``prepare_state_dependence`` data. For every two-primitive task
the probe is asked to decode, from the hidden state at each decoder layer:

- ``x1`` - the grid after the first primitive (the intermediate state);
- ``x2`` - the gold output, and ``x0`` - the input (controls);
- ``x2_swapped`` - what executing the two primitives in the reverse order produces. On order-dependent tasks
  this is the answer a model gives when it applies both primitives in the original frame instead of
  re-reading the updated grid, so decoding it is direct evidence for that failure mode;
- scalars: which primitive is first / second, the geometric state after the first primitive, the shift so far.

Grid probes are one linear map shared across positions: the hidden state of the token at canvas position p
must predict the target grid's colour at that same position p, so a probe cannot move pixels around - it can
only read a state that is already laid out in canvas coordinates.

Feature sources: ``single`` (A, whole concept token), ``sequence`` (M2, ordered primitive tokens, one
forward), ``stepwise_step1`` and ``stepwise_step2`` (B, one forward per primitive; step 2 runs on the gold
intermediate). Probes are trained on train-split tasks only, selected on val and evaluated on test and on the
held-out pairs stratified by state dependence.
"""
import argparse
import copy
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .concept_schemas import V1Schema
from .data import canvas, read_json, write_json
from .prepare_concept_synthetic import EmptyCropError, INDEX
from .state_dependence import executor_path, stratum
from .stepwise_executor import (NUM_CLASSES, build_steps, limited, load_executors, load_split_data,
                                onehot_slots, program_in_order)

SCHEMA = V1Schema()
SOURCES = ('single', 'sequence', 'stepwise_step1', 'stepwise_step2')
GRID_TARGETS = ('x1', 'x2', 'x2_swapped', 'x0')
SCALAR_TARGETS = {'first_primitive': len(SCHEMA.families), 'second_primitive': len(SCHEMA.families),
                  'geometry_after_first': 20, 'shift_after_first': 17}
VARIANT_OF = {'single': 'single_shot', 'sequence': 'sequence_oneshot',
              'stepwise_step1': 'stepwise_final', 'stepwise_step2': 'stepwise_final'}


def scalar_labels(steps):
    """Labels describing the program state, all readable from the concept vector alone."""
    first, second = steps[0], steps[1]
    prefix = [0] * len(first)
    for slot in ('rotate', 'reflect', 'translate_direction', 'translate_amount'):
        prefix[INDEX[slot]] = first[INDEX[slot]]
    rot, refl = prefix[INDEX['rotate']], prefix[INDEX['reflect']]
    direction, amount = prefix[INDEX['translate_direction']], prefix[INDEX['translate_amount']]
    return {'first_primitive': SCHEMA.family_index(first), 'second_primitive': SCHEMA.family_index(second),
            'geometry_after_first': rot * 5 + refl,
            'shift_after_first': 0 if not direction else (direction - 1) * 4 + amount}


def target_grids(row, data, tid, index, side):
    """Canvases for one demonstration (index 0-3) or the query (index 4)."""
    item = data[tid]
    chain = item['query'] if index == 4 else item['demos'][index]
    raw = row['test'][0]['input'] if index == 4 else row['train'][index]['input']
    grids = {'x0': chain[0], 'x1': chain[1], 'x2': chain[-1]}
    try:
        grids['x2_swapped'] = canvas(program_in_order(raw, item['steps'][::-1]).tolist(), side)
    except (ValueError, IndexError, EmptyCropError):
        pass
    return grids


def layer_states(model, hidden):
    """Hidden states after the embedding and after every decoder layer (matches ``decoder(hidden)``)."""
    states = [hidden]
    for layer in model.decoder.layers:
        hidden = layer(hidden)
        states.append(hidden)
    return states


def source_states(source, executors, x, x1, step_lists, vectors, device):
    """Per-layer states of the pixel tokens for one feature source."""
    model = executors[0]
    grid = x1 if source == 'stepwise_step2' else x
    pixels = model.color(grid).flatten(1, 2) + model.position()
    if source == 'sequence':
        tokens = torch.stack([model.rule_token(onehot_slots([sl[k] for sl in step_lists]).to(device))
                              for k in range(len(step_lists[0]))], 1)
        hidden = torch.cat([tokens + model.step_embed[:tokens.shape[1]], pixels], 1)
        prefix = tokens.shape[1]
    else:
        if source == 'single':
            formal = vectors
        else:
            formal = [sl[0 if source == 'stepwise_step1' else 1] for sl in step_lists]
        token = model.rule_token(onehot_slots(formal).to(device))
        hidden = torch.cat([token[:, None], pixels], 1)
        prefix = 1
    return [state[:, prefix:] for state in layer_states(model, hidden)]


@torch.no_grad()
def collect(source, executors, data, by_id, samples, device, side, batch=64):
    """Features per layer (cpu, fp16) plus grid and scalar targets for (task, pair index) samples."""
    features, grids, scalars = None, defaultdict(list), defaultdict(list)
    available = []
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        chain = [data[t]['demos'][i] if i < 4 else data[t]['query'] for t, i in chunk]
        x = torch.stack([c[0] for c in chain]).to(device)
        x1 = torch.stack([c[1] for c in chain]).to(device)
        step_lists = [data[t]['steps'] for t, _ in chunk]
        vectors = [data[t]['vector'] for t, _ in chunk]
        states = source_states(source, executors, x, x1, step_lists, vectors, device)
        if features is None:
            features = [[] for _ in states]
        for layer, state in enumerate(states):
            features[layer].append(state.half().cpu())
        for t, i in chunk:
            target = target_grids(by_id[t], data, t, i, side)
            available.append({k: k in target for k in GRID_TARGETS})
            for name in GRID_TARGETS:
                grids[name].append(target.get(name, target['x0']))
            for name, label in scalar_labels(data[t]['steps']).items():
                scalars[name].append(label)
    return ([torch.cat(f) for f in features],
            {k: torch.stack(v).flatten(1) for k, v in grids.items()},
            {k: torch.tensor(v) for k, v in scalars.items()},
            {k: torch.tensor([a[k] for a in available]) for k in GRID_TARGETS})


def train_probe(train_x, train_y, val_x, val_y, classes, device, steps=400, batch=8192, lr=3e-3):
    """One linear probe; the checkpoint is selected on validation loss."""
    probe = nn.Linear(train_x.shape[-1], classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(0)
    best = None
    for step in range(1, steps + 1):
        index = torch.randint(0, len(train_x), (min(batch, len(train_x)),), generator=generator)
        loss = F.cross_entropy(probe(train_x[index].to(device).float()), train_y[index].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                val = F.cross_entropy(probe(val_x.to(device).float()), val_y.to(device)).item()
            if best is None or val < best[0]:
                best = (val, copy.deepcopy(probe.state_dict()))
    probe.load_state_dict(best[1])
    return probe.eval().requires_grad_(False)


@torch.no_grad()
def grid_scores(probe, features, targets, mask, device, side, batch=256):
    """Cell accuracy and exact-grid rate of a shared per-position probe."""
    cells = correct = exact = total = 0
    for start in range(0, len(features), batch):
        keep = mask[start:start + batch]
        if not keep.any():
            continue
        f = features[start:start + batch][keep].to(device).float()
        y = targets[start:start + batch][keep].to(device)
        pred = probe(f).argmax(-1)
        hit = pred == y
        correct += int(hit.sum())
        cells += y.numel()
        exact += int(hit.all(-1).sum())
        total += len(y)
    return {'cell_accuracy': correct / max(cells, 1), 'exact': exact / max(total, 1), 'grids': total}


@torch.no_grad()
def scalar_scores(probe, features, targets, device):
    pooled = features.mean(1).to(device).float()
    return {'accuracy': float((probe(pooled).argmax(-1).cpu() == targets).float().mean()), 'grids': len(targets)}


def two_step_samples(data, tids, indices):
    return [(t, i) for t in tids if len(data[t]['steps']) == 2 for i in indices]


def nontrivial(grids, name):
    """x1 is only informative when it differs from both the input and the output."""
    if name != 'x1':
        return torch.ones(len(grids['x1']), dtype=torch.bool)
    return ~((grids['x1'] == grids['x0']).all(-1) | (grids['x1'] == grids['x2']).all(-1))


def run_probe(a):
    device = torch.device(a.device)
    annotations, rows, ids, parts = load_split_data(a)
    by_id = {r['task_id']: r for r in rows}
    splits = ('train', 'val', 'test', 'ood_pair')
    eval_ids = {sp: limited(parts[sp], a) for sp in splits}
    data = build_steps([by_id[t] for sp in splits for t in eval_ids[sp]], annotations, a.side)
    strata = defaultdict(list)
    for t in eval_ids['ood_pair']:
        key = stratum(annotations[t])
        if key:
            strata[key].append(t)
    sample_sets = {'train': two_step_samples(data, eval_ids['train'][:a.probe_tasks], range(4)),
                   'val': two_step_samples(data, eval_ids['val'][:max(a.probe_tasks // 4, 1)], [4]),
                   'test': two_step_samples(data, eval_ids['test'], [4])}
    for key, tids in strata.items():
        sample_sets[key] = two_step_samples(data, tids, [4])

    results = {'samples': {k: len(v) for k, v in sample_sets.items()}, 'sources': {}}
    for seed in a.seeds:
        for source in SOURCES:
            executors = load_executors(executor_path(a.out_root, VARIANT_OF[source], seed), device)
            packed = None  # release the previous source's features before building the next
            packed = {name: collect(source, executors, data, by_id, samples, device, a.side)
                      for name, samples in sample_sets.items()}
            layers = len(packed['train'][0])
            for layer in range(layers):
                for name in GRID_TARGETS:
                    train_f, train_g, _, train_ok = packed['train']
                    val_f, val_g, _, val_ok = packed['val']
                    keep = train_ok[name] & nontrivial(train_g, name)
                    probe = train_probe(train_f[layer][keep].flatten(0, 1), train_g[name][keep].flatten(),
                                        val_f[layer].flatten(0, 1), val_g[name].flatten(),
                                        NUM_CLASSES, device, a.probe_steps)
                    for split, (f, g, _, ok) in packed.items():
                        scores = grid_scores(probe, f[layer], g[name], ok[name] & nontrivial(g, name),
                                             device, a.side)
                        results['sources'].setdefault(f'{source}|{seed}', {}).setdefault(
                            name, {}).setdefault(split, {})[str(layer)] = scores
                for name, classes in SCALAR_TARGETS.items():
                    train_f, _, train_s, _ = packed['train']
                    val_f, _, val_s, _ = packed['val']
                    probe = train_probe(train_f[layer].mean(1), train_s[name], val_f[layer].mean(1),
                                        val_s[name], classes, device, a.probe_steps)
                    for split, (f, _, s, _) in packed.items():
                        results['sources'].setdefault(f'{source}|{seed}', {}).setdefault(
                            name, {}).setdefault(split, {})[str(layer)] = scalar_scores(probe, f[layer],
                                                                                        s[name], device)
                shown = results['sources'][f'{source}|{seed}']
                score = lambda n: round(shown[n]['test'][str(layer)].get('exact')
                                        if n in GRID_TARGETS else shown[n]['test'][str(layer)]['accuracy'], 3)
                print(seed, source, 'layer', layer,
                      {n: score(n) for n in ('x1', 'x2', 'first_primitive')}, flush=True)
    out = Path(a.out_root) / 'controls'
    write_json(out / 'state_probe.json', results)
    print('Wrote', out / 'state_probe.json')


SOURCE_LABELS = {'single': 'Single-shot (A)', 'sequence': 'Primitive sequence (M2)',
                 'stepwise_step1': 'Stepwise, step 1 (B)', 'stepwise_step2': 'Stepwise, step 2 (B)'}
SOURCE_COLORS = {'single': '#eb6834', 'sequence': '#1baf7a', 'stepwise_step1': '#2a78d6',
                 'stepwise_step2': '#eda100'}
SOURCE_ZH = {'single': '单步 A', 'sequence': 'primitive 序列 M2', 'stepwise_step1': '逐步 B：第一步',
             'stepwise_step2': '逐步 B：第二步（输入已是 x1，probe 的健全性对照）'}
SPLIT_ZH = {'test': 'test（已见组合）', 'core|dependent': '核心对照：顺序重要',
            'core|independent': '核心对照：顺序不重要', 'family|dependent': '族级：顺序重要',
            'family|independent': '族级：顺序不重要'}
PLOT_SPLITS = ('core|dependent', 'core|independent')
PLOT_TITLES = {'core|dependent': 'Order matters (must re-read x1)',
               'core|independent': 'Order does not matter'}


def pooled(results, source, target, split):
    """Mean over seeds of the per-layer score for one (source, target, split)."""
    runs = [v for k, v in results['sources'].items() if k.split('|')[0] == source]
    layers = sorted(runs[0][target][split], key=int)
    key = 'exact' if target in GRID_TARGETS else 'accuracy'
    return [sum(r[target][split][layer][key] for r in runs) / len(runs) for layer in layers]


def style(ax, title, layers=None):
    ax.set_title(title, fontsize=9, pad=8)
    if layers:
        ax.set_xticks(range(layers))
    ax.set_xlabel('decoder layer (0 = embedding)', fontsize=8)
    ax.set_ylim(-.04, 1.06)
    ax.grid(axis='y', color='#d7d6d2', linewidth=.6, alpha=.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#b4b3ae')
    ax.tick_params(labelsize=8, colors='#52514e', length=3)


def write_figure(fig, figure_dir, name):
    import matplotlib.pyplot as plt
    out = Path(figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg'):
        fig.savefig(out / f'{name}.{suffix}', bbox_inches='tight',
                    facecolor='#fcfcfb' if suffix == 'png' else 'none')
    plt.close(fig)


def figure_intermediate(results, figure_dir, sources):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    splits = [s for s in PLOT_SPLITS if s in results['samples']]
    fig, axes = plt.subplots(1, len(splits), figsize=(4.4 * len(splits), 3.5), sharey=True, dpi=200,
                             squeeze=False)
    for ax, split in zip(axes[0], splits):
        for source in sources:
            values = pooled(results, source, 'x1', split)
            ax.plot(range(len(values)), values, color=SOURCE_COLORS[source], linewidth=2,
                    marker='o', markersize=5, label=SOURCE_LABELS[source], clip_on=False)
        style(ax, PLOT_TITLES.get(split, split), len(values))
    axes[0][0].set_ylabel('intermediate state x1 decoded exactly', fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(.5, -.04))
    fig.suptitle('Is the intermediate grid linearly decodable inside the executor?', fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, .95))
    write_figure(fig, figure_dir, 'intermediate_probe')


BAR_SPLITS = (('test', 'seen\ncombinations'), ('core|dependent', 'unseen pair\norder matters'),
              ('core|independent', 'unseen pair\norder-free'), ('family|dependent', 'unseen family\norder matters'),
              ('family|independent', 'unseen family\norder-free'))


def figure_strata(results, figure_dir, sources=('single', 'sequence', 'stepwise_step1')):
    """Last-layer x1 recovery per stratum: the single pass builds the state only where it has seen the pair."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    splits = [(key, label) for key, label in BAR_SPLITS if key in results['samples']]
    width, gap = .26, .02
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
    for position, source in enumerate(sources):
        offset = (position - (len(sources) - 1) / 2) * (width + gap)
        values = [pooled(results, source, 'x1', key)[-1] for key, _ in splits]
        ax.bar([i + offset for i in range(len(splits))], values, width, color=SOURCE_COLORS[source],
               label=SOURCE_LABELS[source], zorder=3)
    style(ax, 'Intermediate state x1 recovered at the last decoder layer')
    ax.set_xlabel('')
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels([label for _, label in splits], fontsize=7.5)
    ax.set_ylabel('decoded exactly', fontsize=8)
    ax.legend(frameon=False, fontsize=8, ncol=len(sources), loc='upper center', bbox_to_anchor=(.5, 1.02))
    fig.tight_layout()
    write_figure(fig, figure_dir, 'intermediate_probe_by_stratum')


def run_report(a):
    results = read_json(Path(a.out_root) / 'controls' / 'state_probe.json')
    sources = [s for s in SOURCES if any(k.split('|')[0] == s for k in results['sources'])]
    seeds = len({k.split('|')[1] for k in results['sources']})
    splits = [s for s in ('test', *PLOT_SPLITS, 'family|dependent', 'family|independent')
              if s in results['samples']]
    last = lambda source, target, split: pooled(results, source, target, split)[-1]
    best = lambda source, target, split: max(pooled(results, source, target, split))
    lines = [
        '# 中间状态 probe：执行器内部到底建立了什么？', '',
        f'冻结执行器 + 线性 probe，{seeds} seed 均值。probe 只在 train 划分（已见组合）上训练，按 val 选 checkpoint。',
        '网格 probe 是一个在所有位置共享的线性映射：画布位置 p 的隐藏状态要预测目标网格在同一位置 p 的颜色，'
        '所以 probe 不能搬动像素，只能读出已经按画布坐标摆好的状态。', '',
        '指标是整幅网格完全解码正确的比例。x1 只统计 x1 既不等于输入也不等于输出的任务。', '',
        '## 1. 中间状态 x1 是否可解码（最后一层 / 最好的一层）', '',
        '| 特征来源 | ' + ' | '.join(SPLIT_ZH.get(s, s) for s in splits) + ' |',
        '|---|' + '---:|' * len(splits)]
    for source in sources:
        cells = [f'{last(source, "x1", s):.1%} / {best(source, "x1", s):.1%}' for s in splits]
        lines.append(f'| {SOURCE_ZH[source]} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 2. 对照：输入 x0 与最终输出 x2（最后一层）', '',
              '| 特征来源 | 目标 | ' + ' | '.join(SPLIT_ZH.get(s, s) for s in splits) + ' |',
              '|---|---|' + '---:|' * len(splits)]
    for source in sources:
        for target, name in (('x0', '输入 x0'), ('x2', '最终输出 x2')):
            lines.append(f'| {SOURCE_ZH[source]} | {name} | '
                         + ' | '.join(f'{last(source, target, s):.1%}' for s in splits) + ' |')
    lines += ['', '## 3. 失败模式：解出来的是正确答案，还是"交换顺序"的结果', '',
              '只统计顺序重要的未见组合。交换顺序的结果 = 两个 primitive 在原坐标系里各做各的。', '',
              '| 特征来源 | 分层 | 正确输出 x2 | 交换顺序的结果 |', '|---|---|---:|---:|']
    for source in sources:
        for split in [s for s in ('core|dependent', 'family|dependent') if s in splits]:
            lines.append(f'| {SOURCE_ZH[source]} | {SPLIT_ZH[split]} | {last(source, "x2", split):.1%} | '
                         f'{last(source, "x2_swapped", split):.1%} |')
    lines += ['', '## 4. primitive identity 是否可解码（最后一层，test）', '',
              'identity 对每个模型都是平凡可得的（token 由 concept 向量决定），这里作为对照：identity 在，state 不一定在。', '',
              '| 特征来源 | ' + ' | '.join(SCALAR_TARGETS) + ' |', '|---|' + '---:|' * len(SCALAR_TARGETS)]
    for source in sources:
        lines.append(f'| {SOURCE_ZH[source]} | '
                     + ' | '.join(f'{last(source, name, "test"):.1%}' for name in SCALAR_TARGETS) + ' |')
    lines += ['', '![intermediate probe](figures/intermediate_probe.png)', '',
              '逐层解码中间网格 x1 的比例。左为顺序重要的未见组合，右为顺序不重要的未见组合。'
              '橙 = 单步 A，绿 = primitive 序列 M2，蓝 = 逐步 B 第一步，'
              '黄 = 逐步 B 第二步（它的输入本来就是 x1，是健全性对照）。', '',
              '![intermediate probe by stratum](figures/intermediate_probe_by_stratum.png)', '',
              '最后一层能否解码出中间网格 x1，按分层比较。单步执行器只在已见组合上建立了中间状态，'
              '未见组合上建不出来；逐步执行器在所有分层上都建立了它。', '',
              '## 复现', '', '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.state_probe probe --seeds {" ".join(map(str, a.seeds))}',
              f'.venv/Scripts/python.exe -m arc_latent.state_probe report --seeds {" ".join(map(str, a.seeds))}',
              '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    figure_intermediate(results, a.figure_dir, sources)
    figure_strata(results, a.figure_dir)
    print('Wrote', a.report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['probe', 'report'])
    p.add_argument('--report', default='reports/INTERMEDIATE_PROBE_ZH.md')
    p.add_argument('--figure-dir', default='reports/figures')
    p.add_argument('--visual', default='data/synthetic_concepts_v1_state/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1_state/annotations.json')
    p.add_argument('--out-root', default='runs/state_dependence')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--probe-tasks', type=int, default=300)
    p.add_argument('--probe-steps', type=int, default=400)
    p.add_argument('--max-tasks-per-split', type=int, default=0)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'probe': run_probe, 'report': run_report}[args.command](args)

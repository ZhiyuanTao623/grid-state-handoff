"""Stage 2 for the v2 object domain: is composition, not single steps, what the single-shot executor misses?

Stage 1 (``v2_primitives``) made the single steps learnable on the narrowed rule space: selectors ``color`` and
``touching_border``, every object action except ``crop``, every grid transform. This module tests composition on
exactly that space.

Data (``prepare``): fresh identifiable tasks built only from narrowed vectors. ``ood_pair`` tasks are annotated
with ``ood_pair_kind``:

- ``cross_step``: the held pair joins the object step and the grid transform (fill_bbox+rotate,
  keep_only+reflect). Both steps are seen primitives; only their combination is new - a composition test.
- ``within_step``: the held pair lies inside the object step (touching_border+recolor). That object step was
  never trained, so this is primitive-level generalisation and is reported separately, like ``ood_param``.

``ood_depth`` holds out selector x action x transform triples whose pairs are all seen - a composition test.

Training (``train``): the single-shot executor A and the stepwise executor B start from the same stage-1
executor and see the same data. Every update is half composite train tasks (A: whole concept, one forward;
B: soft chaining, final-output loss only) and half balanced single-step transitions, so neither forgets the
primitives. ``reference`` runs the stage-1 executor with no composite training as a zero-shot stepwise chain.
``diagnose`` reports, per stratum, A's local competence on gold intermediates, both full accuracies and the gap.
"""
import argparse
import copy
import multiprocessing
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from . import prepare_object_concepts as objects
from . import stepwise_executor as se
from .concept_rule_token import SPLITS, load_rows, summarize
from .data import read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor
from .stage_a import grid_loss
from .training_checkpoint import load_resume, save_resume
from .v2_primitives import cell, cell_accuracy

SIDE = 22
TRANSFORM_FAMILIES = {'rotate', 'reflect'}
MODES = {'single_shot': 'single', 'stepwise_final': 'hard'}


def narrow(vec):
    """The rule space on which stage 1 passed: colour / border selectors, no crop."""
    return vec[0] in (3, 4) and vec[2] != 7


def narrow_primitive(step):
    step = tuple(step)
    is_transform = step[0] == 0 and step[6] != 0
    return is_transform or narrow(step)


def ood_pair_kind(vec):
    held = objects.family_pairs(vec) & objects.HELD_PAIRS
    if not held:
        return None
    return 'cross_step' if any(set(p) & TRANSFORM_FAMILIES for p in held) else 'within_step'


def stratum(annotation, split):
    if split == 'ood_pair':
        return f"ood_pair:{annotation['ood_pair_kind']}"
    return split


# ---------------------------------------------------------------- data

def run_prepare(a):
    se.set_schema('v2')
    rng = random.Random(a.data_seed)
    groups = {k: [v for v in vs if narrow(v)] for k, vs in objects.vector_groups().items()}
    train_vectors = groups['seen'] if not a.train_vectors else rng.sample(groups['seen'], a.train_vectors)
    plan = [(v, 'train') for v in train_vectors for _ in range(a.train_per_vector)]
    plan += [(v, 'val') for v in rng.sample(groups['seen'], a.val)]
    plan += [(v, 'test') for v in rng.sample(groups['seen'], a.test)]
    for v in groups['ood_pair']:
        plan += [(v, 'ood_pair')] * (a.cross_step_tasks if ood_pair_kind(v) == 'cross_step' else a.within_step_tasks)
    plan += [(v, 'ood_depth') for v in rng.sample(groups['ood_depth'], min(a.ood_depth, len(groups['ood_depth'])))]
    plan += [(v, 'ood_param') for v in rng.sample(groups['ood_param'], min(a.ood_param, len(groups['ood_param'])))]
    jobs = [(v, rng.getrandbits(64)) for v, _ in plan]
    with multiprocessing.Pool(a.workers) as pool:
        tasks = pool.map(objects._job, jobs, chunksize=4)

    train_inputs = set()
    for (vec, split), pairs in zip(plan, tasks):
        if pairs and split == 'train':
            train_inputs.update(str(p['input']) for p in pairs)
    visual, annotations, skipped, overlap = [], [], Counter(), Counter()
    for (vec, split), pairs in zip(plan, tasks):
        if pairs is None:
            skipped[split] += 1
            continue
        if split != 'train' and any(str(p['input']) in train_inputs for p in pairs):
            overlap[split] += 1
            continue
        tid = f'N{rng.getrandbits(80):020x}'
        visual.append({'task_id': tid, 'split': split, 'train': pairs[:4], 'test': pairs[4:]})
        annotations.append({'task_id': tid, 'concept_vector': list(vec), 'concepts': dict(zip(objects.NAMES, vec)),
                            'active_operations': objects.families(vec), 'descriptions': objects.descriptions(vec),
                            'ood_pair_kind': ood_pair_kind(vec) if split == 'ood_pair' else None,
                            'steps': len(se.SCHEMA.decompose(vec)),
                            'source': 'object_concept_narrow_generator'})
    rng.shuffle(visual)
    counts = Counter(r['split'] for r in visual)
    kinds = Counter(a_['ood_pair_kind'] for a_ in annotations if a_['ood_pair_kind'])
    out = Path(a.data)
    write_json(out / 'visual.json', visual)
    write_json(out / 'annotations.json', annotations)
    write_json(out / 'provenance.json', {
        'narrowing': 'selector in {touching_border, color}; action != crop; every grid transform',
        'vectors_per_group': {k: len(v) for k, v in groups.items()},
        'tasks_per_split': dict(counts), 'ood_pair_kinds': dict(kinds),
        'skipped_unidentifiable': dict(skipped), 'dropped_for_train_input_overlap': dict(overlap),
        'held_pairs_cross_step': sorted('+'.join(sorted(p)) for p in objects.HELD_PAIRS if set(p) & TRANSFORM_FAMILIES),
        'held_pairs_within_step': sorted('+'.join(sorted(p)) for p in objects.HELD_PAIRS
                                         if not set(p) & TRANSFORM_FAMILIES),
        'args': vars(a)})
    print({'tasks': len(visual), 'splits': dict(counts), 'ood_pair_kinds': dict(kinds), 'skipped': dict(skipped),
           'overlap_dropped': dict(overlap)})


def load_task_data(a):
    se.set_schema('v2')
    annotations = {r['task_id']: r for r in read_json(Path(a.data) / 'annotations.json')}
    rows = load_rows(Path(a.data) / 'visual.json', annotations)
    parts = {s: [r['task_id'] for r in rows if r['split'] == s] for s in SPLITS}
    data = se.build_steps(rows, annotations, SIDE)
    return annotations, rows, parts, data


def load_primitives(path):
    """Balanced single-step transitions of stage 1, restricted to the narrowed primitives."""
    cache = torch.load(path, map_location='cpu', weights_only=False)
    primitives = [tuple(p) for p in cache['primitives']]
    keep = torch.tensor([narrow_primitive(primitives[s]) for s in cache['step'].tolist()])
    return primitives, {'step': cache['step'][keep], 'x': cache['x'][keep], 'y': cache['y'][keep]}


# ---------------------------------------------------------------- training

def new_executor(a, device):
    executor = RuleTokenExecutor(SIDE, se.SCHEMA.formal_dim, a.dim, a.layers).to(device)
    state = torch.load(a.init, map_location=device, weights_only=False)
    executor.load_state_dict((state['models'] if 'models' in state else [state['model']])[0])
    return nn.ModuleList([executor])


def primitive_loss(model, prims, primitives, count, rng, device):
    index = torch.tensor([rng.randrange(len(prims['step'])) for _ in range(count)])
    steps = [primitives[s] for s in prims['step'][index].tolist()]
    x, y = prims['x'][index].long().to(device), prims['y'][index].long().to(device)
    return grid_loss(model.execute(x, model.rule_token(se.onehot_slots(steps).to(device))), y)


def run_train(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_root) / f'{a.variant}_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    inputs = [str(Path(a.data) / 'visual.json'), str(Path(a.data) / 'annotations.json')]
    hashes = {p: sha256(p) for p in inputs}
    annotations, rows, parts, data = load_task_data(a)
    primitives, prims = load_primitives(a.primitive_cache)
    _, prims_test = load_primitives(a.primitive_test)
    executors = new_executor(a, device)
    model = executors[0]
    opt = torch.optim.AdamW(executors.parameters(), lr=a.lr, weight_decay=.01)
    # Warm up from zero: fresh Adam statistics otherwise move every weight by ~lr per step and wreck the
    # stage-1 primitives within a few dozen updates (98% -> 48% after 20 steps without warm-up).
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step + 1) / max(a.warmup, 1)))
    half = a.batch // 2
    best, history = None, []
    resume_path = out / 'resume.pt'
    identity = {'kind': 'v2_composition', 'variant': a.variant, 'seed': a.seed,
                'layers': a.layers, 'dim': a.dim, 'batch': a.batch, 'lr': a.lr,
                'warmup': a.warmup, 'init': a.init, 'input_hashes': hashes}
    start_step = 0
    if resume_path.exists():
        start_step, best, history = load_resume(
            resume_path, model=executors, optimizer=opt, scheduler=schedule, rng=rng, identity=identity)
        print(f'Resumed {resume_path} after step {start_step}', flush=True)
    for step in range(start_step + 1, a.steps + 1):
        executors.train()
        chunk = rng.choices(parts['train'], k=half)
        if a.variant == 'single_shot':
            task_loss = se.single_loss(model, data, chunk, rng, device)
        else:
            task_loss = se.soft_chain_loss(executors, data, chunk, rng, device)
        # Two backward passes with the same total gradient as one on the mean: the stepwise chain and the
        # primitive batch never hold activations at the same time (together they exceed 16 GB at 8 layers).
        opt.zero_grad(set_to_none=True)
        (task_loss / 2).backward()
        prim_loss = primitive_loss(model, prims, primitives, a.batch - half, rng, device)
        (prim_loss / 2).backward()
        loss = (task_loss.detach() + prim_loss.detach()) / 2
        torch.nn.utils.clip_grad_norm_(executors.parameters(), 1.)
        opt.step()
        schedule.step()
        if step % a.eval_every == 0 or step == a.steps:
            executors.eval()
            val = se.validation_loss(a.variant, executors, data, parts['val'], device)
            history.append({'step': step, 'train_loss': loss.item(), 'task_loss': task_loss.item(), 'val_loss': val})
            print(a.variant, history[-1], flush=True)
            if best is None or val < best[0]:
                best = (val, step, copy.deepcopy(executors.state_dict()))
        if step % a.checkpoint_every == 0 or step == a.steps:
            save_resume(resume_path, step=step, model=executors, optimizer=opt, scheduler=schedule,
                        best=best, history=history, rng=rng, identity=identity)
    executors.load_state_dict(best[2])
    executors.eval().requires_grad_(False)

    results = evaluate_all(executors, MODES[a.variant], annotations, parts, data, device)
    results['primitive_competence'] = cell_accuracy(model, prims_test, primitives, device)
    print('primitive competence', round(results['primitive_competence']['overall'], 3), flush=True)
    torch.save({'models': [m.state_dict() for m in executors], 'config': model.config,
                'executor_class': 'RuleTokenExecutor', 'best_step': best[1], 'variant': a.variant},
               out / 'executor.pt')
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'best_step': best[1], 'best_val_loss': best[0], 'history': history,
        'parameters': sum(p.numel() for p in executors.parameters()), 'train_tasks': len(parts['train']),
        'primitive_transitions': len(prims['step']), 'initialised_from': a.init,
        'batch': {'composite_tasks': half, 'primitive_transitions': a.batch - half},
        'selection': 'validation composite query loss under the variant training mode'})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'query_outputs_used_for_training': False, 'wall_seconds': time.time() - started})
    resume_path.unlink(missing_ok=True)
    print('Completed', a.variant, 'in', round(time.time() - started, 1), 'seconds')


@torch.no_grad()
def evaluate_all(executors, mode, annotations, parts, data, device):
    results = {}
    for split in ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth'):
        tids = parts[split]
        correct, step_ok, first_error = se.evaluate(executors, se.query_items(data, tids), device, mode)
        results[split] = summarize([correct[t] for t in tids], tids, annotations)
        results[split].update(teacher_forced_step_accuracy=step_ok, first_error_step=first_error)
        if split == 'ood_pair':
            for kind in ('cross_step', 'within_step'):
                sub = [t for t in tids if annotations[t]['ood_pair_kind'] == kind]
                results[f'ood_pair:{kind}'] = summarize([correct[t] for t in sub], sub, annotations)
        print(split, round(results[split]['task_exact'], 3), flush=True)
    return results


def run_reference(a):
    """The stage-1 executor, never trained on compositions, chained step by step."""
    device = torch.device(a.device)
    annotations, rows, parts, data = load_task_data(a)
    executors = se.load_executors(a.init, device)
    results = evaluate_all(executors, 'hard', annotations, parts, data, device)
    write_json(Path(a.out_root) / 'controls' / 'frozen_reference.json', results)


# ---------------------------------------------------------------- diagnosis and report

def run_diagnose(a):
    device = torch.device(a.device)
    annotations, rows, parts, data = load_task_data(a)
    frozen = se.load_executors(a.init, device)
    per_seed = []
    for seed in a.seeds:
        single = se.load_executors(Path(a.out_root) / f'single_shot_seed{seed}' / 'executor.pt', device)
        stepwise = se.load_executors(Path(a.out_root) / f'stepwise_final_seed{seed}' / 'executor.pt', device)
        records = {}
        for split in ('test', 'ood_pair', 'ood_depth', 'ood_param'):
            tids = [t for t in parts[split] if len(data[t]['steps']) >= 2]
            batch = se.task_level_records(single, stepwise, data, tids, device)
            correct, _, _ = se.evaluate(frozen, se.query_items(data, tids), device, 'hard')
            for t, r in batch.items():
                r['stratum'] = stratum(annotations[t], split)
                r['frozen_full'] = bool(correct[t])
            records.update(batch)
        per_seed.append(records)
    pooled = se.pool_records(per_seed, 'stratum')
    frozen_rate = {}
    for key in pooled:
        hits = [r['frozen_full'] for records in per_seed for r in records.values() if r['stratum'] == key]
        frozen_rate[key] = sum(hits) / len(hits)
    write_json(Path(a.out_root) / 'controls' / 'diagnose.json',
               {'seeds': a.seeds, 'strata': pooled, 'frozen_reference_full': frozen_rate,
                'records': {str(s): r for s, r in zip(a.seeds, per_seed)}})
    print({k: {m: round(v[m], 3) for m in ('A_local_all', 'A_full', 'B_full')} for k, v in pooled.items()})


def mean_std(values):
    if not values:
        return '—'
    mean = sum(values) / len(values)
    if len(values) == 1:
        return f'{mean:.1f}'
    std = (sum((x - mean) ** 2 for x in values) / (len(values) - 1)) ** .5
    return f'{mean:.1f} ± {std:.1f}'


def run_report(a):
    root = Path(a.out_root)
    provenance = read_json(Path(a.data) / 'provenance.json')
    frozen = read_json(root / 'controls' / 'frozen_reference.json')
    diag = read_json(root / 'controls' / 'diagnose.json')
    seeds = diag['seeds']
    runs = {v: [read_json(root / f'{v}_seed{s}' / 'results.json') for s in seeds
                if (root / f'{v}_seed{s}' / 'results.json').exists()] for v in MODES}
    columns = [('test', 'test（已见组合）'), ('ood_pair:cross_step', 'ood_pair 跨步骤（组合）'),
               ('ood_depth', 'ood_depth（组合）'), ('ood_pair:within_step', 'ood_pair 步骤内部（primitive 级）'),
               ('ood_param', 'ood_param（primitive 级）')]
    counts = provenance['tasks_per_split']
    lines = ['# v2 阶段 2：缩小版物体级 concept 上的组合泛化', '',
             f'规则范围：{provenance["narrowing"]}。整题精确正确率（%），{len(seeds)} 个 seed。', '',
             f'题数：{counts}；ood_pair 分类 {provenance["ood_pair_kinds"]}。', '',
             '## 1. 整题正确率', '',
             '| 方法 | ' + ' | '.join(name for _, name in columns) + ' |', '|---|' + '---:|' * len(columns)]
    labels = {'single_shot': 'A：单步执行（完整 concept 一次前向）', 'stepwise_final': 'B：逐步执行（硬串联）'}
    for variant, results in runs.items():
        lines.append(f'| {labels[variant]} | '
                     + ' | '.join(mean_std([r[key]['task_exact'] * 100 for r in results]) for key, _ in columns) + ' |')
    lines.append('| 零训练参照：阶段 1 执行器直接按步串联 | '
                 + ' | '.join(f"{frozen[key]['task_exact'] * 100:.1f}" for key, _ in columns) + ' |')
    lines += ['', '## 2. 局部能力与 composition gap（只含 2 步题，seed 合计）', '',
              '局部能力 = A 在真实中间输入上把每个 primitive 单独执行都对的比例。', '',
              '| 分层 | 题数 × seed | A 局部能力 | A 整题 | composition gap | B 整题 | B 各步单独都对 | B 最后一步真实输入 | 零训练参照 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, name in columns:
        r = diag['strata'].get(key)
        if r:
            lines.append(f"| {name} | {r['n']} | {r['A_local_all']:.1%} | {r['A_full']:.1%} | "
                         f"{r['composition_gap'] * 100:.1f} | {r['B_full']:.1%} | {r['B_teacher_forced_all']:.1%} | "
                         f"{r['B_oracle_last_step']:.1%} | {diag['frozen_reference_full'][key]:.1%} |")
    lines += ['', '## 3. 组合训练后单步是否保持（均衡单步测试集，整网格正确率）', '',
              '| 模型 | seed | 整体 | 最差类别 |', '|---|---:|---:|---|']
    for variant, results in runs.items():
        for s, r in zip(seeds, results):
            pc = r['primitive_competence']
            worst = pc['worst_cell']
            lines.append(f"| {labels[variant]} | {s} | {pc['overall']:.1%} | {worst}（{pc['cells'][worst]['exact']:.1%}） |")
    lines += ['', '## 4. 组合差距图', '',
              '![v2 composition gap](figures/v2_composition_gap.png)', '',
              '每个标记是一个带参数的组合（3 seed 合计，至少 3 题），面积按该坐标上的组合数开平方缩放。'
              '横轴是单步执行器的局部能力（在真实中间输入上把每个 primitive 单独执行都对的比例），纵轴是整题正确率，'
              '灰线表示两者相等。左图（橙）单步执行、右图（蓝）逐步执行。'
              '左图 x = 1.0 处的一竖列方块就是"每个 primitive 单独都会、整题却做不对"的未见组合；'
              '三角形（步骤内部未见的物体步骤）落在 x ≈ 0，说明那类题失败在单步本身，不是组合问题。', '',
              '## 复现', '', '```powershell',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition prepare',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition train --variant single_shot --seed 0',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition train --variant stepwise_final --seed 0',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition reference',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition diagnose --seeds 0',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition report',
              '.venv/Scripts/python.exe -m arc_latent.v2_composition figure', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


# Same two-panel form as the v1 figure: categorical slots 2 and 1 of the dataviz reference palette
# (validated for chroma, CVD separation and contrast), marker shape carries the stratum.
STRATUM_MARKERS = (('test', 'o', 'seen combinations'),
                   ('ood_pair:cross_step', 's', 'unseen pair (object step x transform)'),
                   ('ood_depth', 'D', 'unseen triple'),
                   ('ood_pair:within_step', '^', 'unseen object step (primitive level)'))


def pooled_by_signature(records_by_seed, min_n=3):
    """Per (stratum, parameterised combination): local competence and both full accuracies."""
    agg = {}
    for records in records_by_seed:
        for r in records.values():
            c = agg.setdefault((r['stratum'], r['signature']), Counter())
            c['n'] += 1
            for m in ('A_local_all', 'A_full', 'B_full'):
                c[m] += int(r[m])
    return {k: {'n': c['n'], **{m: c[m] / c['n'] for m in ('A_local_all', 'A_full', 'B_full')}}
            for k, c in agg.items() if c['n'] >= min_n}


def run_figure(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    diag = read_json(Path(a.out_root) / 'controls' / 'diagnose.json')
    groups = pooled_by_signature(list(diag['records'].values()), a.min_group_tasks)
    surface, ink, ink_secondary, grid = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3de'
    single_color, stepwise_color = '#eb6834', '#2a78d6'
    size = lambda count: 14 + 26 * count ** .5

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.1), dpi=200, sharey=True)
    fig.patch.set_facecolor(surface)
    for ax, (metric, color, label) in zip(axes, (('A_full', single_color, 'Single-shot executor'),
                                                 ('B_full', stepwise_color, 'Stepwise executor'))):
        ax.set_facecolor(surface)
        ax.plot([0, 1], [0, 1], color=grid, linewidth=1, zorder=0)
        for stratum, marker, _ in STRATUM_MARKERS:
            counts = Counter((round(v['A_local_all'], 2), round(v[metric], 2))
                             for (s, _), v in groups.items() if s == stratum)
            if not counts:
                continue
            ax.scatter([x for x, _ in counts], [y for _, y in counts], s=[size(c) for c in counts.values()],
                       marker=marker, color=color, alpha=.75, edgecolors=surface, linewidths=1, zorder=3,
                       clip_on=False)
        ax.set_xlim(-.12, 1.18)
        ax.set_ylim(-.12, 1.18)
        ax.set_title(label, color=ink, fontsize=10, loc='left')
        ax.set_xlabel('Local primitive competence\n(single-shot executor, every primitive correct in isolation)',
                      color=ink, fontsize=8.5)
        ax.tick_params(colors=ink_secondary, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(grid)
        ax.grid(color=grid, linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Full-task accuracy', color=ink, fontsize=9)
    handles = [Line2D([], [], marker=m, linestyle='', color=ink_secondary, markersize=6, label=name)
               for _, m, name in STRATUM_MARKERS]
    handles += [Line2D([], [], marker='o', linestyle='', markerfacecolor='none', markeredgecolor=ink_secondary,
                       markersize=size(c) ** .5, label=f'{c} combination{"s" if c > 1 else ""}') for c in (1, 25, 200)]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7.5, frameon=False, labelcolor=ink,
               bbox_to_anchor=(.5, .0))
    fig.suptitle(f'v2 object domain: composition gap across {len(groups)} parameterised combinations '
                 f'({len(diag["records"])} seeds pooled)', color=ink, fontsize=11, x=.02, ha='left')
    fig.tight_layout(rect=(0, .12, 1, .97))
    out = Path(a.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg'):
        fig.savefig(out / f'v2_composition_gap.{suffix}', bbox_inches='tight',
                    facecolor=surface if suffix == 'png' else 'none')
    plt.close(fig)
    print('Wrote', out / 'v2_composition_gap.png', 'groups', len(groups))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'train', 'reference', 'diagnose', 'report', 'figure'])
    p.add_argument('--figure-dir', default='reports/figures')
    p.add_argument('--min-group-tasks', type=int, default=3)
    p.add_argument('--data', default='data/synthetic_objects_v2_narrow')
    p.add_argument('--out-root', default='runs/v2_composition')
    p.add_argument('--report', default='reports/V2_COMPOSITION_ZH.md')
    p.add_argument('--init', default='runs/v2_primitives/primitive_L8_nocrop_cont_seed0/executor.pt')
    p.add_argument('--primitive-cache', default='data/synthetic_objects_v1_primitives/train_120000_s0.pt')
    p.add_argument('--primitive-test', default='data/synthetic_objects_v1_primitives/test_6000_s2.pt')
    p.add_argument('--variant', choices=list(MODES), default='single_shot')
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--train-per-vector', type=int, default=4)
    p.add_argument('--train-vectors', type=int, default=0, help='0 = every narrowed seen vector (smoke tests only)')
    p.add_argument('--val', type=int, default=300)
    p.add_argument('--test', type=int, default=300)
    p.add_argument('--cross-step-tasks', type=int, default=3)
    p.add_argument('--within-step-tasks', type=int, default=2)
    p.add_argument('--ood-depth', type=int, default=240)
    p.add_argument('--ood-param', type=int, default=150)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=8)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--checkpoint-every', type=int, default=1000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'prepare': run_prepare, 'train': run_train, 'reference': run_reference, 'diagnose': run_diagnose,
     'report': run_report, 'figure': run_figure}[args.command](args)

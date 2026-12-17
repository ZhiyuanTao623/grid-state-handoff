"""A local vision LLM reads demonstration images and writes the rule in the concept template.

Qwen2.5-VL-7B-Instruct (4-bit) sees only the four training demonstrations of a task, rendered
as one image (condition A), or the image plus the same grids as digits (condition B). The
prompt lists the closed phrase vocabulary of ``prepare_concept_synthetic``. Each reply is mapped
to a concept vector by (1) strict parsing and (2) the frozen MiniLM slot classifiers of a
``concept_rule_token`` run, then executed by that run's frozen executor. Nothing is trained
here; query outputs are used for evaluation only.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw

from .concept_rule_token import (execute, load_rows, onehot_slots, predict_slots, summarize,
                                 tensor_cache, tokens_for)
from .data import read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor
from .prepare_concept_synthetic import (CONCEPTS, INDEX, OPERATIONS, all_vectors, descriptions,
                                        is_valid, operations, step_phrases)

PALETTE = ((0, 0, 0), (0, 116, 217), (255, 65, 54), (46, 204, 64), (255, 220, 0),
           (170, 170, 170), (240, 18, 190), (255, 133, 27), (127, 219, 255), (135, 12, 37))
COLOR_NAMES = ('black', 'blue', 'red', 'green', 'yellow', 'gray', 'magenta', 'orange',
               'light blue', 'maroon')
BACKGROUND, GRID_LINE, INK = (255, 255, 255), (85, 85, 85), (60, 60, 60)
CELL, GAP, MARGIN, LABEL = 20, 60, 16, 22
EVAL_SPLITS = ('test', 'ood_param', 'ood_pair', 'ood_depth')
DEFAULT_COUNTS = {'test': 100, 'ood_param': 48, 'ood_pair': 60, 'ood_depth': 60}
BASELINES = ('formal', 'text_concept_first', 'visual_concept')
LABELS = {'formal': '精确concept', 'text_concept_first': '模板文本→concept',
          'visual_concept': '视觉编码器→concept', 'A_parsed': 'A 看图：严格解析',
          'A_classifier': 'A 看图：分类器', 'B_parsed': 'B 图+数字：严格解析',
          'B_classifier': 'B 图+数字：分类器'}


def _alternatives(name):
    return '|'.join(re.escape(v.replace('_', ' ')) for v in CONCEPTS[INDEX[name]][1][1:])


STEP_PATTERNS = (
    (re.compile(rf'rotate the grid ({_alternatives("rotate")}) degrees clockwise'), ('rotate',)),
    (re.compile(rf'reflect the grid across the ({_alternatives("reflect")}) axis'), ('reflect',)),
    (re.compile(rf'shift every cell ({_alternatives("translate_amount")}) cells? '
                rf'({_alternatives("translate_direction")}), filling gaps with black'),
     ('translate_amount', 'translate_direction')),
    (re.compile(rf'replace color ({_alternatives("recolor_source")}) with color '
                rf'({_alternatives("recolor_target")})'), ('recolor_source', 'recolor_target')),
    (re.compile(rf'recolor every nonblack cell as color ({_alternatives("recolor_nonzero")})'),
     ('recolor_nonzero',)),
    (re.compile(r'keep only the (outer border) and turn the interior black'), ('mask',)),
    (re.compile(r'keep only the (interior) and turn the outer border black'), ('mask',)),
    (re.compile(r'crop to the smallest rectangle containing every (nonblack) cell'), ('crop',)),
)
VALUE_ALIASES = {'outer border': 'border', 'nonblack': 'bounding_box'}


def normalize(text):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ''
    line = re.sub(r'^(rule|answer|output)\s*:\s*', '', lines[0], flags=re.I)
    line = re.sub(r'\s+', ' ', line.strip().strip('"\'`*').strip()).lower()
    return line.rstrip('.').strip()


def parse_description(text):
    """Strict inverse of the first description template; None when not an exact template."""
    line = normalize(text)
    if not line:
        return None
    vec = [0] * len(CONCEPTS)
    for step in line.split(', then '):
        for pattern, slots in STEP_PATTERNS:
            match = pattern.fullmatch(step.strip())
            if match:
                break
        else:
            return None
        for slot, raw in zip(slots, match.groups()):
            i = INDEX[slot]
            if vec[i]:
                return None
            vec[i] = CONCEPTS[i][1].index(VALUE_ALIASES.get(raw, raw.replace(' ', '_')))
    vec = tuple(vec)
    if not is_valid(vec) or normalize(descriptions(vec)[0]) != line:
        return None
    return vec


def phrase_catalog():
    groups = {}
    for vec in all_vectors():
        ops = operations(vec)
        if len(ops) == 1:
            groups.setdefault(ops[0], []).append(step_phrases(vec)[0])
    return [(op, groups[op]) for op in OPERATIONS]


def build_prompt(row=None):
    """Template prompt; with ``row``, append that task's training grids as digits."""
    lines = ['The image shows 4 example pairs of a grid puzzle. In each row, the left grid is '
             'the input and the right grid is its output.',
             'Colors: ' + ', '.join(f'{i} {n}' for i, n in enumerate(COLOR_NAMES)) + '.',
             'One hidden rule turns every input into its output. The rule has 1 to 3 steps. Each '
             'step must be copied exactly from the phrases below, at most one phrase per group, '
             'and steps are applied in group order.',
             'Never combine a rotation with a reflection, "replace color" with "recolor every '
             'nonblack cell", or "keep only the outer border" with cropping.', '']
    for k, (op, phrases) in enumerate(phrase_catalog(), 1):
        lines.append(f'Group {k} ({op.replace("_", " ")}):')
        lines += [f'- {phrase}' for phrase in phrases]
    lines += ['', 'Answer with ONE sentence: the chosen phrases in group order, joined by '
              '", then ", with the first letter capitalized and a final period. Output nothing else.',
              'Answer shape (placeholders, not real phrases):',
              '- 1 step: <Phrase>.', '- 2 steps: <First phrase>, then <second phrase>.',
              '- 3 steps: <First phrase>, then <second phrase>, then <third phrase>.']
    if row is not None:
        lines += ['', 'The same 4 example pairs as numbers (rows top to bottom):']
        for k, pair in enumerate(row['train'], 1):
            lines.append(f'Example {k} input:')
            lines += [' '.join(map(str, r)) for r in pair['input']]
            lines.append(f'Example {k} output:')
            lines += [' '.join(map(str, r)) for r in pair['output']]
    return '\n'.join(lines)


def _draw_grid(draw, grid, x0, y0):
    for r, values in enumerate(grid):
        for c, v in enumerate(values):
            draw.rectangle([x0 + c * CELL, y0 + r * CELL, x0 + (c + 1) * CELL - 1,
                            y0 + (r + 1) * CELL - 1], fill=PALETTE[v], outline=GRID_LINE)


def render_demonstrations(row, side=14):
    """One image of the task's training pairs only; the query is never drawn."""
    pairs = row['train']
    heights = [max(len(p['input']), len(p['output'])) * CELL for p in pairs]
    width = 2 * MARGIN + 2 * side * CELL + GAP
    image = Image.new('RGB', (width, MARGIN + sum(LABEL + h + MARGIN for h in heights)), BACKGROUND)
    draw = ImageDraw.Draw(image)
    y = MARGIN
    for k, (pair, h) in enumerate(zip(pairs, heights), 1):
        draw.text((MARGIN, y + 4), f'Example {k}', fill=INK)
        y += LABEL
        _draw_grid(draw, pair['input'], MARGIN, y)
        x = MARGIN + side * CELL
        mid = y + h // 2
        draw.line([(x + 12, mid), (x + GAP - 16, mid)], fill=INK, width=3)
        draw.polygon([(x + GAP - 8, mid), (x + GAP - 18, mid - 7), (x + GAP - 18, mid + 7)], fill=INK)
        _draw_grid(draw, pair['output'], x + GAP, y)
        y += h + MARGIN
    return image


def select_subset(rows, counts, seed):
    rng = random.Random(seed)
    chosen = []
    for split in EVAL_SPLITS:
        ids = sorted(r['task_id'] for r in rows if r['split'] == split)
        chosen += rng.sample(ids, min(counts.get(split, 0), len(ids)))
    return chosen


def parse_counts(text):
    return {k: int(v) for k, v in (item.split('=') for item in text.split(',') if item)}


def load_llm(name, max_pixels):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        name, quantization_config=quant, device_map={'': 0}, torch_dtype=torch.bfloat16).eval()
    return model, AutoProcessor.from_pretrained(name, max_pixels=max_pixels)


@torch.no_grad()
def describe(model, processor, image, prompt, max_new_tokens):
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt').to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None)
    prompt_tokens = int(inputs['input_ids'].shape[1])
    reply = processor.batch_decode(out[:, prompt_tokens:], skip_special_tokens=True)[0]
    return reply.strip(), prompt_tokens


def generate_replies(a, out, subset, by_id):
    replies, model, processor = {}, None, None
    for condition in a.conditions:
        path = out / f'descriptions_{condition}.jsonl'
        done = {}
        if path.exists():
            if not a.resume:
                raise SystemExit(f'{path} exists; pass --resume to continue it')
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    record = json.loads(line)
                    done[record['task_id']] = record
        todo = [t for t in subset if t not in done]
        if todo and model is None:
            model, processor = load_llm(a.model, a.max_pixels)
        with path.open('a', encoding='utf-8') as f:
            for n, tid in enumerate(todo, 1):
                row = by_id[tid]
                started = time.time()
                reply, prompt_tokens = describe(
                    model, processor, render_demonstrations(row, a.side),
                    build_prompt(row if condition == 'B' else None), a.max_new_tokens)
                record = {'task_id': tid, 'reply': reply, 'seconds': time.time() - started,
                          'prompt_tokens': prompt_tokens}
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                f.flush()
                done[tid] = record
                print(condition, f'{n}/{len(todo)}', tid, repr(reply),
                      f'{record["seconds"]:.1f}s', flush=True)
        replies[condition] = done
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.
    del model
    torch.cuda.empty_cache()
    return replies, peak


def main(a):
    started = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(a.source_run)
    inputs = [a.visual, a.annotations, str(source / 'executor.pt'),
              str(source / 'text_slot_classifiers.joblib'), str(source / 'per_task.json')]
    hashes = {p: sha256(p) for p in inputs}
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    by_id = {r['task_id']: r for r in rows}
    counts = {**DEFAULT_COUNTS, **parse_counts(a.per_split)}
    subset = select_subset(rows, counts, a.seed)
    if a.limit:
        subset = subset[:a.limit]
    for tid in subset[:3]:
        render_demonstrations(by_id[tid], a.side).save(out / f'example_{tid}.png')
    (out / 'prompt_A.txt').write_text(build_prompt(), encoding='utf-8')

    replies, peak_gib = generate_replies(a, out, subset, by_id)

    device = torch.device(a.device)
    checkpoint = torch.load(source / 'executor.pt', map_location=device, weights_only=False)
    executor = RuleTokenExecutor(**checkpoint['config']).to(device)
    executor.load_state_dict(checkpoint['model'])
    executor.eval().requires_grad_(False)
    slot_models = joblib.load(source / 'text_slot_classifiers.joblib')['models']
    from sentence_transformers import SentenceTransformer
    text_encoder = SentenceTransformer(a.text_model, device='cpu').eval()
    cache = tensor_cache([by_id[t] for t in subset], executor.side)
    baseline = {r['task_id']: r for r in read_json(source / 'per_task.json')}
    true = np.array([annotations[t]['concept_vector'] for t in subset])

    evaluation = {}
    for condition in a.conditions:
        texts = [replies[condition][t]['reply'] for t in subset]
        parsed = [parse_description(x) for x in texts]
        parsed_valid = np.array([p is not None for p in parsed])
        parsed_vectors = np.array([p if p is not None else (0,) * len(CONCEPTS) for p in parsed])
        embeddings = text_encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                                         convert_to_numpy=True, show_progress_bar=False)
        classified = predict_slots(slot_models, embeddings)
        for name, vectors, valid in (('parsed', parsed_vectors, parsed_valid),
                                     ('classifier', classified, np.ones(len(subset), bool))):
            tokens = tokens_for(executor, onehot_slots(vectors), device)
            correct, _ = execute(executor, subset, cache, tokens, device)
            evaluation[f'{condition}_{name}'] = {
                'correct': [bool(c and v) for c, v in zip(correct, valid)],
                'vectors': vectors, 'valid': valid}

    sources = {s: [baseline[t]['correct'][s] for t in subset] for s in BASELINES}
    sources.update({k: v['correct'] for k, v in evaluation.items()})
    baseline_vectors = {s: np.array([baseline[t]['predicted_vectors'][s] for t in subset])
                        for s in ('text_concept_first', 'visual_concept')}
    split_of = {t: by_id[t]['split'] for t in subset}
    results = {}
    for split in EVAL_SPLITS + ('all',):
        idx = [i for i, t in enumerate(subset) if split in ('all', split_of[t])]
        if not idx:
            continue
        ids = [subset[i] for i in idx]
        results[split] = {}
        for name, correct in sources.items():
            entry = summarize([correct[i] for i in idx], ids, annotations)
            if name in evaluation or name in baseline_vectors:
                e = evaluation.get(name, {'vectors': baseline_vectors.get(name),
                                          'valid': np.ones(len(subset), bool)})
                v, valid, g = e['vectors'][idx], e['valid'][idx], true[idx]
                entry.update(parse_rate=float(valid.mean()),
                             vector_exact=float(np.mean(np.all(v == g, 1) & valid)),
                             slot_accuracy=float(np.mean((v == g) & valid[:, None])))
            results[split][name] = entry

    per_task = [{'task_id': t, 'split': split_of[t], 'gold_vector': annotations[t]['concept_vector'],
                 'gold_description': annotations[t]['descriptions'][0],
                 'replies': {c: replies[c][t]['reply'] for c in a.conditions},
                 'vectors': {k: [int(x) for x in v['vectors'][i]] if v['valid'][i] else None
                             for k, v in evaluation.items()},
                 'correct': {k: bool(c[i]) for k, c in sources.items()}}
                for i, t in enumerate(subset)]
    timing = {c: {'mean_seconds': float(np.mean([replies[c][t]['seconds'] for t in subset])),
                  'mean_prompt_tokens': float(np.mean([replies[c][t]['prompt_tokens'] for t in subset]))}
              for c in a.conditions}
    write_json(out / 'results.json', results)
    write_json(out / 'per_task.json', per_task)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'subset_counts': {s: sum(split_of[t] == s for t in subset)
                                                            for s in EVAL_SPLITS},
        'quantization': '4-bit nf4, double quant, bfloat16 compute', 'decoding': 'greedy',
        'peak_gpu_gib': peak_gib, 'timing': timing,
        'conditions': {'A': 'demonstration image + template prompt',
                       'B': 'demonstration image + the same training grids as digits + template prompt'},
        'visible_to_llm': 'Only the 4 training demonstrations; query input/output are never shown.',
        'prompt_A': build_prompt()})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'wall_seconds': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    write_report(a, results, per_task, timing, peak_gib)
    print('Completed LLM description experiment in', round(time.time() - started, 1), 'seconds')


def write_report(a, results, per_task, timing, peak_gib):
    sources = [s for s in LABELS if s in results['all']]
    llm = [s for s in sources if s not in BASELINES]
    ratio = lambda e: f"{e['correct']}/{e['tasks']}" if e else '—'
    lines = ['# 本机视觉LLM看示例图写规则描述 → concept → token → 执行', '',
             f'模型：`{a.model}`（4-bit nf4，贪心解码）。LLM只看该题4对训练demonstrations的渲染图，'
             '提示词给出全部42个合法步骤短语、分组顺序与组合限制，要求按“第一描述”格式输出一句话。'
             '格式只用占位符说明（不给具体示例句）：冒烟测试中给出两个真实示例句时，模型会照抄示例。'
             '条件A只给图；条件B再附同一批训练网格的数字矩阵，用来区分“看不清图”和“推不出规则”。'
             'query的输入输出从未给LLM。', '',
             f'回复先经两条链路变成concept向量：严格解析（必须与模板逐字一致，否则算失败）；'
             f'或MiniLM编码后交给`{a.source_run}`里已训练的逐槽位分类器。随后都用同一run冻结的执行器解query，'
             '本实验不训练任何模型。基线列取自同一run在这些题上的逐题结果。', '',
             '## 整题成功（query完全正确）', '',
             '| 划分 | ' + ' | '.join(LABELS[s] for s in sources) + ' |', '|---|' + '---:|' * len(sources)]
    for split, entry in results.items():
        lines.append(f'| {split} | ' + ' | '.join(
            f"{entry[s]['correct']}/{entry[s]['tasks']} ({entry[s]['task_exact']:.1%})" for s in sources) + ' |')

    recognition = [s for s in sources if 'vector_exact' in results['all'][s]]
    lines += ['', '“精确concept”是执行器上限：即使描述完全正确，也只能做到这一列。', '',
              '## concept向量识别（解析率 / 向量全对 / 槽位准确率）', '',
              '| 划分 | ' + ' | '.join(LABELS[s] for s in recognition) + ' |',
              '|---|' + '---:|' * len(recognition)]
    for split, entry in results.items():
        lines.append(f'| {split} | ' + ' | '.join(
            f"{entry[s]['parse_rate']:.0%} / {entry[s]['vector_exact']:.1%} / {entry[s]['slot_accuracy']:.1%}"
            for s in recognition) + ' |')

    lines += ['', '## 按操作个数（全部抽样题）', '',
              '| 操作数 | ' + ' | '.join(LABELS[s] for s in sources) + ' |', '|---:|' + '---:|' * len(sources)]
    for k in sorted(results['all']['formal']['by_operation_count']):
        lines.append(f'| {k} | ' + ' | '.join(
            ratio(results['all'][s]['by_operation_count'].get(k)) for s in sources) + ' |')
    lines += ['', '## 按操作（含该操作的抽样题）', '',
              '| 操作 | ' + ' | '.join(LABELS[s] for s in sources) + ' |', '|---|' + '---:|' * len(sources)]
    for op in sorted(results['all']['formal']['by_operation']):
        lines.append(f'| {op} | ' + ' | '.join(
            ratio(results['all'][s]['by_operation'].get(op)) for s in sources) + ' |')

    for condition in a.conditions:
        wrong = [t for t in per_task if t['vectors'][f'{condition}_parsed'] != t['gold_vector']][:8]
        lines += ['', f'## 条件{condition}的典型错误（前{len(wrong)}条）', '',
                  '| 划分 | 正确描述 | LLM回复 |', '|---|---|---|']
        for t in wrong:
            reply = t['replies'][condition].replace('|', '/').replace('\n', ' ')
            lines.append(f"| {t['split']} | {t['gold_description']} | {reply} |")

    lines += ['', '## 设置', '',
              f'- 抽样（固定seed {a.seed}，只取评价划分）：' + '、'.join(
                  f"{s} {results[s]['formal']['tasks']}" for s in EVAL_SPLITS if s in results) + '。',
              f'- 峰值显存约{peak_gib:.1f} GiB；图像上限`max_pixels={a.max_pixels}`。'] + [
              f"- 条件{c}：平均每题{v['mean_seconds']:.1f}秒，输入约{v['mean_prompt_tokens']:.0f} token。"
              for c, v in timing.items()]
    lines += ['', '## 边界', '',
              '- 提示词给出闭合词表，LLM做的是“从42个短语里选并组合”，不是开放式描述。',
              '- 严格解析不接受任何措辞偏差；分类器链路更宽容，但它只在模板句上训练过。',
              '- 单次贪心生成、单个4-bit模型、抽样子集；结论只适用于该模型与本合成数据。',
              '- 执行器上限不是100%（见“精确concept”列），整题成功同时受描述正确率和执行器限制。', '',
              '## 复现', '', '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.llm_describe --source-run {a.source_run} '
              f'--model {a.model} --conditions {",".join(a.conditions)} --seed {a.seed} '
              f'--out {a.out} --report {a.report}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--source-run', default='runs/concept_rule_token_512_l4_extra20k')
    p.add_argument('--out', default='runs/llm_describe_qwen25vl7b')
    p.add_argument('--report', default='reports/LLM_DESCRIBE_QWEN25VL7B_ZH.md')
    p.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--conditions', type=lambda s: s.split(','), default=['A', 'B'])
    p.add_argument('--per-split', default='', help='e.g. test=100,ood_pair=60')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--max-pixels', type=int, default=1_100_000)
    p.add_argument('--max-new-tokens', type=int, default=100)
    p.add_argument('--text-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    main(p.parse_args())

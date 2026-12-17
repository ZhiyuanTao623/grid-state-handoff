"""Claude API baseline on the composable concept tasks.

Protocol ``describe``: the model reads the four training demonstrations as digit grids and
writes the rule with the closed phrase vocabulary of ``prepare_concept_synthetic``; the sentence
is parsed strictly to a concept vector and executed by a frozen concept executor.
Protocol ``direct``: the model also reads the query input and writes the output grid itself.

The query output is never sent to the API; it is used for scoring only. Spend is computed from
the usage the API returns and capped by ``--budget-usd``. No refusal fallback is enabled, so every
answer comes from the named model; refusals are recorded and scored as failures.
"""
import argparse
import importlib
import json
import re
import time
from pathlib import Path

import anthropic
import numpy as np
import torch
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from .concept_rule_token import execute, load_rows, onehot_slots, summarize, tensor_cache, tokens_for
from .data import read_json, sha256, write_json
from .llm_describe import (DEFAULT_COUNTS, EVAL_SPLITS, parse_counts, parse_description,
                           phrase_catalog, select_subset)
from .own_rule_token import RuleTokenExecutor
from .prepare_concept_synthetic import apply_concepts as v1_apply_concepts

# USD per million tokens (input, output), Anthropic first-party prices.
PRICES = {'claude-opus-5': (5.0, 25.0), 'claude-fable-5-1': (10.0, 50.0), 'claude-sonnet-5': (2.0, 10.0)}
PROTOCOLS = ('describe', 'direct', 'direct_vocab')
BATCH_DISCOUNT = .5  # Message Batches API bills all token usage at 50%.
PUZZLE = ('This is a grid transformation puzzle. Grids use digits 0-9 as colors; 0 is black. '
          'One hidden rule turns every example input into its output.')


# Grids are sent in the standard ARC JSON format. In the pilot, the same tasks written as
# space-separated digit matrices were refused 10/10 by Claude Opus 5 (stop_details.category
# "cyber", a false positive on long numeric blocks); ARC JSON was answered normally.
GRID_FORMAT = 'ARC JSON'


def grid_json(grid):
    return json.dumps(grid, separators=(',', ':'))


def demonstrations_text(row):
    return ('The training examples in standard ARC JSON format (grids are lists of rows):\n'
            + json.dumps({'train': [{'input': p['input'], 'output': p['output']} for p in row['train']]},
                         separators=(',', ':')))


def vocabulary_lines(schema=None):
    """The closed rule vocabulary shown to the model (v1 phrase groups, or a schema's instructions)."""
    if schema is not None:
        return list(schema.describe_instructions())
    lines = ['The rule has 1 to 3 steps. Each step must be copied exactly from the phrases below, at '
             'most one phrase per group, and the steps are applied in group order.',
             'Never combine a rotation with a reflection, "replace color" with "recolor every nonblack '
             'cell", or "keep only the outer border" with cropping.', '']
    for k, (op, phrases) in enumerate(phrase_catalog(), 1):
        lines.append(f'Group {k} ({op.replace("_", " ")}):')
        lines += [f'- {phrase}' for phrase in phrases]
    return lines


def answer_lines(schema=None):
    if schema is not None:
        return list(schema.answer_format())
    return ['End your reply with exactly one line of the form',
            'ANSWER: <First phrase>, then <second phrase>, then <third phrase>.',
            'using as many phrases as the rule has steps (1 step: "ANSWER: <Phrase>."), the first '
            'letter capitalized and a final period.']


def describe_prompt(row, schema=None):
    return '\n'.join([PUZZLE, *vocabulary_lines(schema), '', demonstrations_text(row), '', *answer_lines(schema)])


def query_lines(row):
    query = row['test'][0]['input']
    return [f'Test input ({len(query)} rows x {len(query[0])} columns): {grid_json(query)}', '',
            'Apply the same rule to the test input. End your reply with the output grid inside '
            '<output></output> tags, one row per line, digits separated by single spaces.']


def direct_prompt(row):
    return '\n'.join([PUZZLE, '', demonstrations_text(row), '', *query_lines(row)])


def direct_vocab_prompt(row, schema=None):
    """Direct answering with the same rule-vocabulary prior the describe protocol receives."""
    return '\n'.join([PUZZLE, 'The hidden rule is built only from the steps described below.',
                      *vocabulary_lines(schema), '', demonstrations_text(row), '', *query_lines(row)])


def parse_answer_line(text):
    found = re.findall(r'ANSWER:\s*(.+)', text or '')
    return found[-1].strip() if found else None


def parse_grid(text):
    blocks = re.findall(r'<output>(.*?)</output>', text or '', re.S)
    if not blocks:
        return None
    try:
        grid = [[int(v) for v in line.split()] for line in blocks[-1].strip().splitlines() if line.strip()]
    except ValueError:
        return None
    if not grid or len({len(r) for r in grid}) != 1 or any(not 0 <= v <= 9 for r in grid for v in r):
        return None
    return grid


def usage_cost(model, usage):
    price_in, price_out = PRICES[model]
    cache_write = getattr(usage, 'cache_creation_input_tokens', None) or 0
    cache_read = getattr(usage, 'cache_read_input_tokens', None) or 0
    return (usage.input_tokens * price_in + cache_write * price_in * 1.25 + cache_read * price_in * .1
            + usage.output_tokens * price_out) / 1e6


def call_model(client, model, effort, max_tokens, prompt):
    with client.messages.stream(model=model, max_tokens=max_tokens, thinking={'type': 'adaptive'},
                                output_config={'effort': effort},
                                messages=[{'role': 'user', 'content': prompt}]) as stream:
        message = stream.get_final_message()
    return ''.join(b.text for b in message.content if b.type == 'text'), message


def prompt_for(protocol, row, schema=None):
    if protocol == 'describe':
        return describe_prompt(row, schema)
    if protocol == 'direct_vocab':
        return direct_vocab_prompt(row, schema)
    return direct_prompt(row)


def build_record(protocol, row, annotations, text, message, cost, seconds=None, batch_id=None, schema=None):
    tid = row['task_id']
    if protocol == 'describe':
        answer = parse_answer_line(text)
        parse = schema.parse_description if schema is not None else parse_description
        vector = parse(answer) if answer else None
        parsed = list(vector) if vector else None
        vector_exact, grid_exact = parsed == annotations[tid]['concept_vector'], None
    else:
        parsed = parse_grid(text)
        vector_exact, grid_exact = None, parsed == row['test'][0]['output']
    return {'protocol': protocol, 'task_id': tid, 'split': row['split'], 'model': message.model,
            'stop_reason': message.stop_reason,
            'refusal_category': getattr(message.stop_details, 'category', None),
            'refusal_explanation': getattr(message.stop_details, 'explanation', None),
            'text': text, 'parsed': parsed, 'vector_exact': vector_exact, 'grid_exact': grid_exact,
            'input_tokens': message.usage.input_tokens, 'output_tokens': message.usage.output_tokens,
            'cost_usd': cost, 'seconds': seconds, 'message_id': message.id, 'batch_id': batch_id}


def round_robin(subset, by_id):
    """Interleave splits so that a budget-truncated prefix still covers every split."""
    groups = {}
    for tid in subset:
        groups.setdefault(by_id[tid]['split'], []).append(tid)
    out, queues = [], list(groups.values())
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def run_sync(a, client, subset, by_id, annotations, done, spent, log_path, schema=None):
    stopped = False
    with log_path.open('a', encoding='utf-8') as log:
        for protocol in a.protocols:
            for n, tid in enumerate(subset, 1):
                if (protocol, tid) in done:
                    continue
                if spent >= a.budget_usd:
                    stopped = True
                    break
                row = by_id[tid]
                t0 = time.time()
                text, message = call_model(client, a.model, a.effort, a.max_tokens,
                                           prompt_for(protocol, row, schema))
                cost = usage_cost(a.model, message.usage)
                spent += cost
                record = build_record(protocol, row, annotations, text, message, cost, time.time() - t0,
                                      schema=schema)
                log.write(json.dumps(record, ensure_ascii=False) + '\n')
                log.flush()
                done[(protocol, tid)] = record
                print(f"{protocol} {n}/{len(subset)} {row['split']} parsed={record['parsed'] is not None} "
                      f"vector={record['vector_exact']} grid={record['grid_exact']} "
                      f"out_tokens={message.usage.output_tokens} ${cost:.3f} total=${spent:.2f} "
                      f"{record['seconds']:.0f}s", flush=True)
            if stopped:
                print(f'Budget ${a.budget_usd:.2f} reached; stopping before new calls.', flush=True)
                break
    return spent, stopped


def collect_batch(a, client, entry, by_id, annotations, done, spent, log_path, schema=None):
    while True:
        batch = client.messages.batches.retrieve(entry['batch_id'])
        if batch.processing_status == 'ended':
            break
        c = batch.request_counts
        print(f"[{time.strftime('%H:%M:%S')}] {entry['protocol']} batch {batch.id}: {batch.processing_status} "
              f"processing={c.processing} succeeded={c.succeeded} errored={c.errored}", flush=True)
        time.sleep(a.poll_seconds)
    failures, batch_usd = [], 0.
    with log_path.open('a', encoding='utf-8') as log:
        for result in client.messages.batches.results(entry['batch_id']):
            protocol, tid = result.custom_id.split('__', 1)
            if result.result.type != 'succeeded':
                failures.append({'protocol': protocol, 'task_id': tid, 'type': result.result.type})
                continue
            if (protocol, tid) in done:
                continue
            message = result.result.message
            text = ''.join(b.text for b in message.content if b.type == 'text')
            cost = usage_cost(a.model, message.usage) * BATCH_DISCOUNT
            spent += cost
            batch_usd += cost
            record = build_record(protocol, by_id[tid], annotations, text, message, cost,
                                  batch_id=entry['batch_id'], schema=schema)
            log.write(json.dumps(record, ensure_ascii=False) + '\n')
            done[(protocol, tid)] = record
    entry.update(collected=True, failures=failures, actual_usd=batch_usd,
                 ended_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    print(f"{entry['protocol']} batch {entry['batch_id']} collected: {entry['tasks'] - len(failures)} ok, "
          f"{len(failures)} failed, ${batch_usd:.2f} (estimate ${entry['estimated_usd']:.2f}); total ${spent:.2f}",
          flush=True)
    return spent


def run_batches(a, client, subset, by_id, annotations, done, spent, log_path, out, schema=None):
    state_path = out / 'batches.json'
    state = read_json(state_path) if state_path.exists() else []
    for entry in state:
        if not entry.get('collected'):
            spent = collect_batch(a, client, entry, by_id, annotations, done, spent, log_path, schema)
            write_json(state_path, state)
    estimates = {'describe': a.est_describe_usd, 'direct': a.est_direct_usd, 'direct_vocab': a.est_direct_usd}
    stopped = False
    for protocol in a.protocols:
        pending = [t for t in round_robin(subset, by_id) if (protocol, t) not in done]
        if a.max_tasks:
            pending = pending[:a.max_tasks]
        room = max(0, int((a.budget_usd - spent) // estimates[protocol]))
        if room < len(pending):
            stopped = True
            print(f'{protocol}: budget allows {room}/{len(pending)} tasks at ${estimates[protocol]}/task', flush=True)
            pending = pending[:room]
        if not pending:
            continue
        requests = [Request(custom_id=f'{protocol}__{tid}', params=MessageCreateParamsNonStreaming(
            model=a.model, max_tokens=a.max_tokens, thinking={'type': 'adaptive'},
            output_config={'effort': a.effort},
            messages=[{'role': 'user', 'content': prompt_for(protocol, by_id[tid], schema)}])) for tid in pending]
        batch = client.messages.batches.create(requests=requests)
        entry = {'batch_id': batch.id, 'protocol': protocol, 'tasks': len(pending),
                 'estimated_usd': estimates[protocol] * len(pending),
                 'submitted_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'collected': False}
        state.append(entry)
        write_json(state_path, state)
        print('submitted', entry, flush=True)
        spent = collect_batch(a, client, entry, by_id, annotations, done, spent, log_path, schema)
        write_json(state_path, state)
    return spent, stopped, state


def load_log(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r['protocol'], r['task_id'])] = r
    return done


def main(a):
    started = time.time()
    if a.model not in PRICES:
        raise SystemExit(f'No price table for {a.model}; add it to PRICES first')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    schema = importlib.import_module(a.schema) if a.schema else None
    source = Path(a.source_run) if a.source_run != 'none' else None
    inputs = [a.visual, a.annotations] + ([str(source / 'executor.pt'), str(source / 'per_task.json')]
                                          if source else [])
    hashes = {p: sha256(p) for p in inputs}
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    by_id = {r['task_id']: r for r in rows}
    subset = select_subset(rows, {**DEFAULT_COUNTS, **parse_counts(a.per_split)}, a.seed)
    log_path = out / 'calls.jsonl'
    done = load_log(log_path)
    spent = sum(r['cost_usd'] for r in done.values())
    client = anthropic.Anthropic(max_retries=4, timeout=900.0)
    batches = []
    if a.mode == 'batch':
        spent, stopped_for_budget, batches = run_batches(a, client, subset, by_id, annotations, done, spent,
                                                         log_path, out, schema)
    else:
        spent, stopped_for_budget = run_sync(a, client, subset, by_id, annotations, done, spent, log_path,
                                             schema)

    # Describe answers are scored by exact program execution of the parsed vector (a perfect executor)
    # and, when a source run is given, by its frozen executor. Direct grids are scored as returned.
    apply = schema.apply_concepts if schema is not None else v1_apply_concepts
    slots = len(next(iter(annotations.values()))['concept_vector'])
    correct = {}
    for protocol in a.protocols:
        records = [done[(protocol, t)] for t in subset if (protocol, t) in done]
        if protocol != 'describe':
            correct[protocol] = {r['task_id']: bool(r['grid_exact']) for r in records}
            continue
        oracle = {}
        for r in records:
            query = by_id[r['task_id']]['test'][0]
            try:
                grid = np.asarray(apply(query['input'], tuple(r['parsed']))) if r['parsed'] is not None else None
                oracle[r['task_id']] = grid is not None and grid.tolist() == query['output']
            except ValueError:
                oracle[r['task_id']] = False
        correct['describe_oracle'] = oracle
        if source is not None and records:
            device = torch.device(a.device)
            checkpoint = torch.load(source / 'executor.pt', map_location=device, weights_only=False)
            executor = RuleTokenExecutor(**checkpoint['config']).to(device)
            executor.load_state_dict(checkpoint['model'])
            executor.eval().requires_grad_(False)
            ids = [r['task_id'] for r in records]
            vectors = [r['parsed'] or [0] * slots for r in records]
            cache = tensor_cache([by_id[t] for t in ids], executor.side)
            ok, _ = execute(executor, ids, cache, tokens_for(executor, onehot_slots(vectors), device), device)
            correct['describe'] = {t: bool(c and r['parsed'] is not None) for t, c, r in zip(ids, ok, records)}

    ours = {r['task_id']: r['correct'] for r in read_json(source / 'per_task.json')} if source else {}
    varc_path = Path(a.varc_run) / 'per_task.jsonl'
    varc = {}
    if varc_path.exists():
        for line in varc_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                varc[r['task_id']] = r['ttt']['task_strict_top1']
    results = {}
    for split in EVAL_SPLITS + ('all',):
        ids = [t for t in subset if split in ('all', by_id[t]['split'])
               and all((p, t) in done for p in a.protocols)]
        if not ids:
            continue
        entry = {f'claude_{k}': summarize([correct[k][t] for t in ids], ids, annotations) for k in correct}
        if ours:
            for name in ('formal', 'text_concept_first', 'visual_concept'):
                entry[f'ours_{name}'] = summarize([ours[t][name] for t in ids], ids, annotations)
        if varc and all(t in varc for t in ids):
            entry['varc_ttt'] = summarize([varc[t] for t in ids], ids, annotations)
        if 'describe' in a.protocols:
            recs = [done[('describe', t)] for t in ids]
            entry['describe_parse_rate'] = sum(r['parsed'] is not None for r in recs) / len(recs)
            entry['describe_vector_exact'] = sum(bool(r['vector_exact']) for r in recs) / len(recs)
        if 'direct' in a.protocols:
            entry['direct_parse_rate'] = sum(done[('direct', t)]['parsed'] is not None for t in ids) / len(ids)
        results[split] = entry

    all_records = list(done.values())
    spend = {p: {'calls': sum(r['protocol'] == p for r in all_records),
                 'usd': sum(r['cost_usd'] for r in all_records if r['protocol'] == p),
                 'mean_output_tokens': (sum(r['output_tokens'] for r in all_records if r['protocol'] == p)
                                        / max(1, sum(r['protocol'] == p for r in all_records))),
                 'mean_input_tokens': (sum(r['input_tokens'] for r in all_records if r['protocol'] == p)
                                       / max(1, sum(r['protocol'] == p for r in all_records)))}
             for p in a.protocols}
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'subset': subset, 'spend': spend,
        'total_usd': sum(r['cost_usd'] for r in all_records), 'stopped_for_budget': stopped_for_budget,
        'prices_usd_per_mtok': PRICES[a.model], 'refusal_fallback': False, 'mode': a.mode,
        'batch_discount': BATCH_DISCOUNT if a.mode == 'batch' else None, 'batches': batches,
        'thinking': 'adaptive', 'effort': a.effort, 'grid_format': GRID_FORMAT,
        'refusals': sum(r['stop_reason'] == 'refusal' for r in all_records),
        'visible_to_model': 'describe: 4 training demonstrations; direct: 4 training demonstrations + query input.'})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'query_output_sent_to_api': False,
                                    'wall_seconds_this_invocation': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    write_report(a, results, spend, all_records, subset, annotations, correct)
    print(json.dumps({'spend': spend, 'all': {k: (v['task_exact'] if isinstance(v, dict) else v)
                                              for k, v in results.get('all', {}).items()}},
                     ensure_ascii=False, indent=1))


def write_report(a, results, spend, records, subset, annotations, correct):
    labels = {'claude_describe': f'{a.model}：写concept描述→我们的执行器',
              'claude_describe_oracle': f'{a.model}：写concept描述→程序精确执行（完美执行器）',
              'claude_direct': f'{a.model}：直接输出答案网格',
              'claude_direct_vocab': f'{a.model}：直接输出答案网格＋给规则词表',
              'ours_formal': '我们：精确concept（执行器上限）',
              'ours_text_concept_first': '我们：标准文本→concept',
              'ours_visual_concept': '我们：视觉→concept', 'varc_ttt': 'VARC＋TTT（top-1）'}
    splits = [s for s in EVAL_SPLITS + ('all',) if s in results]
    keys = [k for k in labels if any(k in results[s] for s in splits)]
    lines = [f'# Claude API基线：{a.model}', '',
             f'同一批抽样评价题（seed {a.seed}）。模型以ARC JSON格式看到该题4对训练demonstrations；'
             '“直接答题”协议另给query输入。query输出从未发送给API。'
             f'adaptive thinking，effort={a.effort}，max_tokens={a.max_tokens}，未启用拒答回退（全部回答来自该模型）。', '',
             '## 整题成功（query完全正确）', '', '| 方法 | ' + ' | '.join(splits) + ' |', '|---|' + '---:|' * len(splits)]
    for k in keys:
        lines.append(f'| {labels[k]} | ' + ' | '.join(
            f"{results[s][k]['correct']}/{results[s][k]['tasks']}" if k in results[s] else '—' for s in splits) + ' |')
    by_key = {(r['protocol'], r['task_id']): r for r in records}
    lines += ['', '## 拒答与只计作答题的成功率', '',
              '拒答（stop_reason=refusal）计入上表失败；下表另报只计非拒答题时的整题成功，便于区分“拒答”与“答错”。', '',
              '| 协议 | 划分 | 拒答 | 作答题数 | 作答题中query全对 |', '|---|---|---:|---:|---:|']
    for p in a.protocols:
        for s in splits:
            ids = [t for t in subset if (p, t) in by_key and (s == 'all' or by_key[(p, t)]['split'] == s)]
            answered = [t for t in ids if by_key[(p, t)]['stop_reason'] != 'refusal']
            scores = correct[p] if p in correct else correct[f'{p}_oracle']
            ok = sum(scores[t] for t in answered)
            lines.append(f"| {p} | {s} | {len(ids) - len(answered)}/{len(ids)} | {len(answered)} | "
                         f"{ok}/{len(answered)} ({ok / max(len(answered), 1):.1%}) |")
    if 'describe' in a.protocols:
        lines += ['', '## 描述协议的识别', '', '| 划分 | 可严格解析 | concept向量全对 |', '|---|---:|---:|']
        for s in splits:
            lines.append(f"| {s} | {results[s]['describe_parse_rate']:.0%} | {results[s]['describe_vector_exact']:.0%} |")
    lines += ['', '## 费用', '', '| 协议 | 调用数 | 花费 | 平均输入token | 平均输出token（含thinking） |', '|---|---:|---:|---:|---:|']
    for p, v in spend.items():
        lines.append(f"| {p} | {v['calls']} | ${v['usd']:.2f} | {v['mean_input_tokens']:.0f} | {v['mean_output_tokens']:.0f} |")
    discount = '，Batch API按50%计' if a.mode == 'batch' else ''
    lines += ['', f"合计 ${sum(v['usd'] for v in spend.values()):.2f}（按API返回的usage与每百万token "
              f"${PRICES[a.model][0]}/${PRICES[a.model][1]} 计算{discount}）。", '']
    wrong = [r for r in records if r['protocol'] == 'describe' and not r['vector_exact']][:6]
    if wrong:
        lines += ['## 描述协议的错误示例', '', '| 划分 | 正确描述 | 模型ANSWER |', '|---|---|---|']
        for r in wrong:
            answer = (parse_answer_line(r['text']) or '（未给出ANSWER行）').replace('|', '/')
            lines.append(f"| {r['split']} | {annotations[r['task_id']]['descriptions'][0]} | {answer} |")
    refused = sum(r['stop_reason'] == 'refusal' for r in records)
    lines += ['', '## 边界', '',
              f'- 网格以ARC JSON格式发送；本次拒答{refused}/{len(records)}次（计为失败）。试点中同样的题目写成'
              '空格分隔的数字矩阵时，Opus 5 10/10拒答（stop_details.category=cyber，对长数字块的误判），'
              '因此改用ARC标准JSON格式。',
              '- 抽样子集、单次生成；数字很小时只作趋势参考。',
              '- 描述协议受我们执行器上限限制；直接答题协议不受限，但需要模型自己算出整张网格。', '',
              '## 复现', '', '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.llm_api_baseline --mode {a.mode} --schema "{a.schema}" '
              f'--visual {a.visual} --annotations {a.annotations} --source-run {a.source_run} '
              f'--model {a.model} --effort {a.effort} '
              f'--per-split "{a.per_split}" --protocols {" ".join(a.protocols)} --budget-usd {a.budget_usd} '
              f'--out {a.out} --report {a.report}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--source-run', default='runs/concept_rule_token_512_l4_extra20k',
                   help="concept_rule_token run whose executor scores describe answers; 'none' to skip")
    p.add_argument('--schema', default='',
                   help="concept schema module, e.g. arc_latent.prepare_object_concepts ('' = v1 concepts)")
    p.add_argument('--varc-run', default='runs/varc_concept_baseline_512')
    p.add_argument('--out', default='runs/llm_api_opus5')
    p.add_argument('--report', default='reports/LLM_API_OPUS5_ZH.md')
    p.add_argument('--model', default='claude-opus-5')
    p.add_argument('--effort', default='high', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    p.add_argument('--max-tokens', type=int, default=32000)
    p.add_argument('--protocols', nargs='+', default=['describe', 'direct'], choices=PROTOCOLS)
    p.add_argument('--per-split', default='test=2,ood_param=1,ood_pair=1,ood_depth=1')
    p.add_argument('--budget-usd', type=float, default=3.0)
    p.add_argument('--mode', default='sync', choices=['sync', 'batch'])
    p.add_argument('--est-describe-usd', type=float, default=.035,
                   help='pessimistic batch cost per describe task, used to cap submissions')
    p.add_argument('--est-direct-usd', type=float, default=.09,
                   help='pessimistic batch cost per direct task, used to cap submissions')
    p.add_argument('--poll-seconds', type=int, default=60)
    p.add_argument('--max-tasks', type=int, default=0,
                   help='batch mode: submit at most this many pending tasks per protocol (0 = all)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    main(parser().parse_args())

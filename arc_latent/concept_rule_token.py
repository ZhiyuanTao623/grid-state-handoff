"""Composable concept vector -> own rule token -> visual executor, with text and visual frontends.

Data: ``prepare_concept_synthetic`` (9 integer concept slots, 0 = not applied, 8-14 grids).

1. A concept encoder (per-slot one-hot -> token) and the executor are trained jointly on
   training demonstrations, without task IDs, selected by validation visual loss, then frozen.
2. Text -> token, from frozen MiniLM embeddings of the first template:
   a) an MLP regresses the exact concept token;
   b) one logistic classifier per slot predicts the concept vector, which the frozen
      concept encoder turns into a token.
3. Visual -> token, from the four demonstrations of a task:
   a) a demonstration encoder regresses the token (token MSE + execution loss through
      the frozen executor);
   b) the same architecture classifies every slot, then the frozen concept encoder.

Every checkpoint or hyperparameter is selected on validation only. Test and OOD query
outputs are used for evaluation only.
"""
import argparse
import copy
import random
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .data import canvas, read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor, encode_language, train_language_mapper
from .prepare_concept_synthetic import CONCEPTS, NAMES, is_valid, make_task
from .stage_a import grid_loss
from .visual import stack

SPLITS = ('train', 'val', 'test', 'ood_param', 'ood_pair', 'ood_depth')
SLOT_SIZES = tuple(len(values) for _, values in CONCEPTS)
SOURCES = ('formal', 'text_regression_first', 'text_regression_paraphrase',
           'text_concept_first', 'text_concept_paraphrase', 'visual_token', 'visual_concept',
           'wrong_vector', 'zero')
SOURCE_LABELS = {
    'formal': '精确concept', 'text_regression_first': '文本回归：第一描述',
    'text_regression_paraphrase': '文本回归：改写', 'text_concept_first': '文本→concept：第一描述',
    'text_concept_paraphrase': '文本→concept：改写', 'visual_token': '视觉→token',
    'visual_concept': '视觉→concept', 'wrong_vector': '错误concept向量', 'zero': '零token'}


def load_rows(visual_path, annotations):
    rows = read_json(visual_path)
    ids = set()
    for r in rows:
        if set(r) != {'task_id', 'split', 'train', 'test'} or r['split'] not in SPLITS:
            raise ValueError('Unexpected visual record or split')
        if r['task_id'] in ids:
            raise ValueError('Duplicate task ID')
        if len(r['train']) != 4 or len(r['test']) != 1:
            raise ValueError('Expected 4 demonstrations and 1 query per task')
        ids.add(r['task_id'])
    if ids != set(annotations):
        raise ValueError('Visual and annotation task IDs differ')
    return rows


def onehot_slots(slots):
    """(n, 9) integer concept vectors -> concatenated per-slot one-hot features."""
    slots = torch.as_tensor(slots, dtype=torch.long)
    return torch.cat([F.one_hot(slots[:, s], n) for s, n in enumerate(SLOT_SIZES)], 1).float()


def check_train_coverage(vectors, train_ids):
    seen = [{int(vectors[t][s]) for t in train_ids} for s in range(len(SLOT_SIZES))]
    missing = {NAMES[s]: sorted(set(range(n)) - seen[s]) for s, n in enumerate(SLOT_SIZES)
               if set(range(n)) - seen[s]}
    if missing:
        raise ValueError(f'Concept values absent from train: {missing}')


def tensor_cache(rows, side):
    return {r['task_id']: {
        'x': torch.stack([canvas(p['input'], side) for p in r['train']]),
        'y': torch.stack([canvas(p['output'], side) for p in r['train']]),
        'qx': canvas(r['test'][0]['input'], side), 'qy': canvas(r['test'][0]['output'], side)}
        for r in rows}


def extra_visual_tasks(train_vectors, count, seed, side, excluded_inputs):
    """Fresh identifiable tasks for training concept vectors only (visual frontends).

    Vectors are visited round-robin in a seeded order. A task is dropped when any of its
    input grids also occurs as an input of a val/test/OOD task.
    """
    rng = random.Random(seed)
    vectors = sorted({tuple(v) for v in train_vectors})
    rng.shuffle(vectors)
    cache, labels, dropped, i = {}, {}, 0, 0
    while len(cache) < count:
        vec = vectors[i % len(vectors)]
        i += 1
        pairs = make_task(vec, rng)[:4]
        if any(grid_key(p['input']) in excluded_inputs for p in pairs):
            dropped += 1
            continue
        tid = f'extra{len(cache):06d}'
        cache[tid] = {'x': torch.stack([canvas(p['input'], side) for p in pairs]).to(torch.uint8),
                      'y': torch.stack([canvas(p['output'], side) for p in pairs]).to(torch.uint8)}
        labels[tid] = torch.tensor(vec)
    return cache, labels, {'tasks': count, 'seed': seed, 'vectors': len(vectors),
                           'dropped_for_eval_input_overlap': dropped}


def grid_key(grid):
    return (len(grid), len(grid[0]), bytes(v for row in grid for v in row))


@torch.no_grad()
def tokens_for(model, features, device, batch=1024):
    return torch.cat([model.rule_token(features[i:i + batch].to(device))
                      for i in range(0, len(features), batch)])


@torch.no_grad()
def execute(model, ids, cache, tokens, device, batch=256):
    """Exact query correctness per task (tokens aligned with ids) and mean query loss."""
    correct, loss = [], 0.
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        x = torch.stack([cache[t]['qx'] for t in chunk]).to(device)
        y = torch.stack([cache[t]['qy'] for t in chunk]).to(device)
        logits = model.execute(x, tokens[i:i + batch].to(device))
        correct += (logits.argmax(1) == y).flatten(1).all(1).tolist()
        loss += grid_loss(logits, y).item() * len(chunk)
    return correct, loss / max(len(ids), 1)


class DemoEncoder(nn.Module):
    """Reads (input, output) demonstrations and emits a rule token plus per-slot logits."""

    def __init__(self, side=14, dim=256, pair_layers=3, task_layers=2, token_dim=512):
        super().__init__()
        self.config = {'side': side, 'dim': dim, 'pair_layers': pair_layers,
                       'task_layers': task_layers, 'token_dim': token_dim}
        self.side = side
        self.color = nn.Embedding(11, dim)
        self.row = nn.Embedding(side, dim // 2)
        self.col = nn.Embedding(side, dim // 2)
        self.role = nn.Embedding(2, dim)
        self.pair_cls = nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.task_cls = nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.pair = stack(dim, pair_layers)
        self.task = stack(dim, task_layers)
        self.token_head = nn.Sequential(nn.Linear(dim, token_dim), nn.GELU(),
                                        nn.Linear(token_dim, token_dim), nn.LayerNorm(token_dim))
        self.slot_heads = nn.ModuleList(nn.Linear(dim, n) for n in SLOT_SIZES)

    def position(self):
        r = self.row.weight[:, None].expand(-1, self.side, -1)
        c = self.col.weight[None].expand(self.side, -1, -1)
        return torch.cat([r, c], -1).flatten(0, 1)[None]

    def forward(self, xs, ys):
        b, k = xs.shape[:2]
        position = self.position()

        def embed(grids, role):
            return self.color(grids.flatten(0, 1)).flatten(1, 2) + position + self.role.weight[role]

        seq = torch.cat([self.pair_cls.expand(b * k, -1, -1), embed(xs, 0), embed(ys, 1)], 1)
        pairs = self.pair(seq)[:, 0].view(b, k, -1)
        task = self.task(torch.cat([self.task_cls.expand(b, -1, -1), pairs], 1))[:, 0]
        return self.token_head(task), [head(task) for head in self.slot_heads]


@torch.no_grad()
def encode_demos(encoder, ids, cache, device, batch=64):
    encoder.eval()
    tokens, logits = [], [[] for _ in SLOT_SIZES]
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        token, slot_logits = encoder(torch.stack([cache[t]['x'] for t in chunk]).to(device),
                                     torch.stack([cache[t]['y'] for t in chunk]).to(device))
        tokens.append(token)
        for s, l in enumerate(slot_logits):
            logits[s].append(l)
    return torch.cat(tokens), [torch.cat(l) for l in logits]


def visual_validation_loss(kind, encoder, executor, ids, cache, gold, vectors, device):
    tokens, logits = encode_demos(encoder, ids, cache, device)
    if kind == 'token':
        target = torch.stack([gold[t] for t in ids])
        return F.mse_loss(tokens, target).item() + execute(executor, ids, cache, tokens, device)[1]
    target = torch.stack([vectors[t] for t in ids]).to(device)
    return sum(F.cross_entropy(l, target[:, s]).item() for s, l in enumerate(logits))


def train_visual_encoder(kind, executor, cache, parts, gold, vectors, a, device, train_pool):
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    encoder = DemoEncoder(a.side, a.visual_dim, a.visual_pair_layers, a.visual_task_layers,
                          executor.config['dim']).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=a.visual_lr, weight_decay=.01)
    best, history = None, []
    for step in range(1, a.visual_steps + 1):
        encoder.train()
        chunk = rng.choices(train_pool, k=a.visual_batch)
        orders = [rng.sample(range(4), 4) for _ in chunk]
        xs = torch.stack([cache[t]['x'][o] for t, o in zip(chunk, orders)]).long().to(device)
        ys = torch.stack([cache[t]['y'][o] for t, o in zip(chunk, orders)]).long().to(device)
        token, logits = encoder(xs, ys)
        if kind == 'token':
            rows = torch.arange(len(chunk), device=device)
            pick = torch.tensor([rng.randrange(4) for _ in chunk], device=device)
            loss = (F.mse_loss(token, torch.stack([gold[t] for t in chunk]))
                    + grid_loss(executor.execute(xs[rows, pick], token), ys[rows, pick]))
        else:
            target = torch.stack([vectors[t] for t in chunk]).to(device)
            loss = sum(F.cross_entropy(l, target[:, s]) for s, l in enumerate(logits))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.)
        opt.step()
        if step % a.visual_eval_every == 0 or step == a.visual_steps:
            val = visual_validation_loss(kind, encoder, executor, parts['val'], cache, gold,
                                         vectors, device)
            history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val})
            print(f'visual_{kind}', history[-1], flush=True)
            if best is None or val < best[0]:
                best = (val, step, copy.deepcopy(encoder.state_dict()))
    encoder.load_state_dict(best[2])
    encoder.eval().requires_grad_(False)
    return encoder, {'best_val_loss': best[0], 'best_step': best[1], 'history': history,
                     'parameters': sum(p.numel() for p in encoder.parameters())}


def predict_slots(models, features):
    return np.stack([m.predict(features) for m in models], 1).astype(np.int64)


def train_slot_classifiers(x_train, v_train, x_val, v_val):
    """One logistic regression per slot; shared C chosen by validation vector accuracy."""
    candidates = []
    for c in (.01, .1, 1., 10., 100.):
        models = [make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
                  .fit(x_train, v_train[:, s]) for s in range(len(SLOT_SIZES))]
        pred = predict_slots(models, x_val)
        exact = float(np.mean(np.all(pred == v_val, 1)))
        slot = float(np.mean(pred == v_val))
        candidates.append(((exact, slot, -c), models,
                           {'C': c, 'validation_vector_exact': exact,
                            'validation_slot_accuracy': slot}))
    _, models, selection = max(candidates, key=lambda z: z[0])
    return models, selection


def summarize(correct, ids, annotations):
    by_count, by_op = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for ok, t in zip(correct, ids):
        ops = annotations[t]['active_operations']
        for bucket in (by_count[str(len(ops))], *(by_op[o] for o in ops)):
            bucket[0] += int(ok)
            bucket[1] += 1
    fmt = lambda d: {k: {'correct': c, 'tasks': n} for k, (c, n) in sorted(d.items())}
    return {'correct': int(sum(correct)), 'tasks': len(correct),
            'task_exact': sum(correct) / max(len(correct), 1),
            'by_operation_count': fmt(by_count), 'by_operation': fmt(by_op)}


def main(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = [a.visual, a.annotations]
    hashes = {p: sha256(p) for p in inputs}
    ann_list = read_json(a.annotations)
    annotations = {r['task_id']: r for r in ann_list}
    rows = load_rows(a.visual, annotations)
    ids = [r['task_id'] for r in rows]
    split_of = {r['task_id']: r['split'] for r in rows}
    parts = {s: [t for t in ids if split_of[t] == s] for s in SPLITS}
    vectors = {t: torch.tensor(annotations[t]['concept_vector']) for t in ids}
    check_train_coverage(vectors, parts['train'])
    features = onehot_slots(torch.stack([vectors[t] for t in ids]))
    formal = dict(zip(ids, features))
    cache = tensor_cache(rows, a.side)
    extra_cache, extra_vectors, extra_info = {}, {}, {'tasks': 0}
    if a.extra_visual_tasks:
        excluded = {grid_key(p['input']) for r in rows if r['split'] != 'train'
                    for p in r['train'] + r['test']}
        extra_cache, extra_vectors, extra_info = extra_visual_tasks(
            [annotations[t]['concept_vector'] for t in parts['train']], a.extra_visual_tasks,
            a.extra_seed, a.side, excluded)
        torch.save({'x': torch.stack([extra_cache[t]['x'] for t in extra_cache]),
                    'y': torch.stack([extra_cache[t]['y'] for t in extra_cache]),
                    'vectors': torch.stack([extra_vectors[t] for t in extra_cache]),
                    'info': extra_info}, out / 'extra_visual_train.pt')
        print('extra visual training tasks', extra_info, flush=True)

    # 1. Concept encoder + executor.
    model = RuleTokenExecutor(a.side, features.shape[1], a.dim, a.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    best, executor_history = None, []
    val_features = torch.stack([formal[t] for t in parts['val']])
    for step in range(1, a.steps + 1):
        model.train()
        chunk = rng.choices(parts['train'], k=a.batch)
        picks = [rng.randrange(4) for _ in chunk]
        x = torch.stack([cache[t]['x'][j] for t, j in zip(chunk, picks)]).to(device)
        y = torch.stack([cache[t]['y'][j] for t, j in zip(chunk, picks)]).to(device)
        f = torch.stack([formal[t] for t in chunk]).to(device)
        loss = grid_loss(model(x, f), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            correct, val_loss = execute(model, parts['val'], cache,
                                        tokens_for(model, val_features, device), device)
            executor_history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val_loss,
                                     'val_task_exact': sum(correct) / len(correct)})
            print('executor', executor_history[-1], flush=True)
            if best is None or val_loss < best[0]:
                best = (val_loss, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval().requires_grad_(False)
    gold = dict(zip(ids, tokens_for(model, features, device)))

    # 2. Text frontends.
    text_first, text_second, text_dim = encode_language(ann_list, a.text_model)
    id_rows = {s: [{'task_id': t} for t in parts[s]] for s in ('train', 'val')}
    mapper, mapper_selection = train_language_mapper(
        model, None, annotations, text_first, text_second,
        {t: formal[t].numpy() for t in ids}, id_rows, device, a.text_steps,
        a.text_eval_every, a.seed)
    embed = lambda source, split: np.stack([source[t].numpy() for t in parts[split]])
    true = lambda split: np.stack([vectors[t].numpy() for t in parts[split]])
    slot_models, slot_selection = train_slot_classifiers(
        embed(text_first, 'train'), true('train'), embed(text_second, 'val'), true('val'))
    print('text slot classifiers', slot_selection, flush=True)

    # 3. Visual frontends, optionally with extra tasks of training vectors.
    extra_ids = list(extra_cache)
    visual_cache, visual_vectors, visual_gold = {**cache, **extra_cache}, {**vectors, **extra_vectors}, dict(gold)
    if extra_ids:
        visual_gold.update(zip(extra_ids, tokens_for(
            model, onehot_slots(torch.stack([extra_vectors[t] for t in extra_ids])), device)))
    pool = parts['train'] + extra_ids
    visual_token, visual_token_selection = train_visual_encoder(
        'token', model, visual_cache, parts, visual_gold, visual_vectors, a, device, pool)
    visual_concept, visual_concept_selection = train_visual_encoder(
        'concept', model, visual_cache, parts, visual_gold, visual_vectors, a, device, pool)

    # Tokens for every source, aligned with ids.
    tokens, predicted = {}, {}
    with torch.no_grad():
        tokens['formal'] = torch.stack([gold[t] for t in ids])
        order = sorted({tuple(v.tolist()) for v in vectors.values()})
        following = {v: order[(i + 1) % len(order)] for i, v in enumerate(order)}
        tokens['wrong_vector'] = tokens_for(model, onehot_slots(
            [following[tuple(vectors[t].tolist())] for t in ids]), device)
        tokens['zero'] = torch.zeros(len(ids), a.dim, device=device)
        for name, source in (('first', text_first), ('paraphrase', text_second)):
            emb = torch.stack([source[t] for t in ids])
            tokens[f'text_regression_{name}'] = mapper(emb.to(device))
            predicted[f'text_concept_{name}'] = predict_slots(slot_models, emb.numpy())
            tokens[f'text_concept_{name}'] = tokens_for(
                model, onehot_slots(predicted[f'text_concept_{name}']), device)
        tokens['visual_token'] = encode_demos(visual_token, ids, cache, device)[0]
        logits = encode_demos(visual_concept, ids, cache, device)[1]
        predicted['visual_concept'] = torch.stack([l.argmax(1) for l in logits], 1).cpu().numpy()
        tokens['visual_concept'] = tokens_for(model, onehot_slots(predicted['visual_concept']), device)

    correct = {s: execute(model, ids, cache, tokens[s], device)[0] for s in SOURCES}
    true_all = np.stack([vectors[t].numpy() for t in ids])
    index = {t: i for i, t in enumerate(ids)}
    results = {}
    for split in SPLITS:
        idx = [index[t] for t in parts[split]]
        results[split] = {}
        for source in SOURCES:
            entry = summarize([correct[source][i] for i in idx], parts[split], annotations)
            if source in predicted:
                p, g = predicted[source][idx], true_all[idx]
                entry.update(vector_exact=float(np.mean(np.all(p == g, 1))),
                             slot_accuracy=float(np.mean(p == g)),
                             valid_vectors=float(np.mean([is_valid(v) for v in p])))
            if source in ('text_regression_first', 'text_regression_paraphrase', 'visual_token'):
                pred, target = tokens[source][idx], tokens['formal'][idx]
                entry.update(token_mse=F.mse_loss(pred, target).item(),
                             token_cosine=F.cosine_similarity(pred, target).mean().item())
            results[split][source] = entry
        print(split, {s: results[split][s]['task_exact'] for s in SOURCES}, flush=True)

    per_task = [{'task_id': t, 'split': split_of[t], 'concept_vector': annotations[t]['concept_vector'],
                 'active_operations': annotations[t]['active_operations'],
                 'correct': {s: bool(correct[s][i]) for s in SOURCES},
                 'predicted_vectors': {s: predicted[s][i].tolist() for s in predicted}}
                for i, t in enumerate(ids)]

    torch.save({'model': model.state_dict(), 'config': model.config, 'best_step': best[1],
                'concepts': CONCEPTS}, out / 'executor.pt')
    torch.save({'model': mapper.state_dict(), 'source_dim': text_dim, 'token_dim': a.dim,
                'selection': mapper_selection, 'text_model': a.text_model}, out / 'language_mapper.pt')
    joblib.dump({'models': slot_models, 'slots': NAMES, 'selection': slot_selection},
                out / 'text_slot_classifiers.joblib')
    for name, encoder, selection in (('visual_token', visual_token, visual_token_selection),
                                     ('visual_concept', visual_concept, visual_concept_selection)):
        torch.save({'model': encoder.state_dict(), 'config': encoder.config,
                    'selection': selection}, out / f'{name}_encoder.pt')
    write_json(out / 'results.json', results)
    write_json(out / 'per_task.json', per_task)
    selections = {'executor': {'best_step': best[1], 'best_val_loss': best[0],
                               'history': executor_history},
                  'text_regression': mapper_selection, 'text_concept': slot_selection,
                  'visual_token': visual_token_selection, 'visual_concept': visual_concept_selection}
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'split_sizes': {s: len(v) for s, v in parts.items()},
        'concept_slots': {name: list(values) for name, values in CONCEPTS},
        'formal_dimensions': int(features.shape[1]), 'token_dimensions': a.dim,
        'language_dimensions': text_dim, 'selections': selections, 'no_task_id': True,
        'extra_visual_training': extra_info,
        'selection_rule': 'Executor: validation query loss. Text regression: validation paraphrase '
                          'token MSE. Text slots: validation paraphrase vector accuracy. Visual: '
                          'validation loss (token: MSE + query loss; concept: slot CE).',
        'test_access': 'Test/OOD query outputs are evaluation only.'})
    write_json(out / 'audit.json', {
        'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
        'no_task_id_parameters': True, 'wall_seconds': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    write_report(a, results, selections, int(features.shape[1]), time.time() - started,
                 len(parts['train']), extra_info)
    print('Completed concept rule-token experiment in', round(time.time() - started, 1), 'seconds')


def write_report(a, results, selections, formal_dim, seconds, train_tasks, extra_info):
    def cell(split, source):
        r = results[split][source]
        return f"{r['correct']}/{r['tasks']} ({r['task_exact']:.1%})"

    def ratio(entry):
        return f"{entry['correct']}/{entry['tasks']}" if entry else '—'

    lines = [f'# 可组合concept → 自有{a.dim}维规则token → 视觉执行：文本与视觉入口', '',
             '沿用[512维自有规则token路线](../PROJECT_SUCCESS_512_ZH.md)，数据换成'
             '`data/synthetic_concepts_v1`：9个整数concept槽位（0=不使用），可组合，网格8–14可变。'
             f'concept向量按槽位one-hot成{formal_dim}维，经concept编码器得到{a.dim}维token；没有task ID。',
             '', '执行器与concept编码器只在train demonstrations上共同训练，按验证query损失选checkpoint后冻结。'
             '之后分别训练两类入口，全部只按验证集选择：', '',
             '- **文本→token**：冻结MiniLM描述向量。连续回归用MLP直接拟合token；'
             '文本→concept为每个槽位一个逻辑回归，预测出整条concept向量后交给冻结的concept编码器。'
             '训练用第一模板，验证与“改写”评价用第二模板（“Apply in order: …”）。',
             '- **视觉→token**：示例编码器读取该题4个demonstrations（每对输入输出联合注意，再跨4对汇总）。'
             '视觉→token直接回归token（token MSE＋经冻结执行器的执行损失）；'
             '视觉→concept逐槽位分类后交给冻结的concept编码器。评价时对该题独立query执行，不做TTT。', '',
             f'配置：执行器{a.layers}层、{a.steps}步；视觉编码器{a.visual_steps}步，训练池为train划分'
             f'{train_tasks}个任务' + (
                 f'＋额外生成{extra_info["tasks"]}个（只取train出现过的concept向量、新随机网格，'
                 f'seed {extra_info["seed"]}；与val/test/OOD任一输入网格重复的任务被丢弃，'
                 f'共丢弃{extra_info["dropped_for_eval_input_overlap"]}个）。执行器与文本入口不使用额外任务。'
                 if extra_info['tasks'] else '，无额外生成任务。'), '',
             '## 整题成功（query完全正确）', '',
             '| 划分 | ' + ' | '.join(SOURCE_LABELS[s] for s in SOURCES) + ' |',
             '|---|' + '---:|' * len(SOURCES)]
    for split in SPLITS:
        lines.append(f'| {split} | ' + ' | '.join(cell(split, s) for s in SOURCES) + ' |')

    lines += ['', 'OOD划分：`ood_param`为未见参数组合（右3、左2、上3、下2；源色+4），'
              '`ood_pair`为训练未共现的操作对，`ood_depth`为3个操作的组合（其中每个操作对都在训练见过）。', '',
              '## concept向量识别', '',
              '| 划分 | 文本第一描述：向量全对 / 槽位 | 文本改写：向量全对 / 槽位 | 视觉：向量全对 / 槽位 |',
              '|---|---:|---:|---:|']
    for split in SPLITS:
        lines.append(f'| {split} | ' + ' | '.join(
            f"{results[split][s]['vector_exact']:.1%} / {results[split][s]['slot_accuracy']:.1%}"
            for s in ('text_concept_first', 'text_concept_paraphrase', 'visual_concept')) + ' |')

    lines += ['', '## 连续token回归与精确token的接近程度', '',
              '| 划分 | 文本第一描述 cos | 文本改写 cos | 视觉→token cos |', '|---|---:|---:|---:|']
    for split in SPLITS:
        lines.append(f'| {split} | ' + ' | '.join(
            f"{results[split][s]['token_cosine']:.3f}"
            for s in ('text_regression_first', 'text_regression_paraphrase', 'visual_token')) + ' |')

    depth_sources = ('formal', 'text_concept_first', 'visual_token', 'visual_concept')
    lines += ['', '## 按操作个数', '',
              '| 划分 | 操作数 | ' + ' | '.join(SOURCE_LABELS[s] for s in depth_sources) + ' |',
              '|---|---:|' + '---:|' * len(depth_sources)]
    for split in SPLITS[1:]:
        for k in sorted(results[split]['formal']['by_operation_count']):
            lines.append(f'| {split} | {k} | ' + ' | '.join(
                ratio(results[split][s]['by_operation_count'].get(k)) for s in depth_sources) + ' |')

    operations = sorted({op for split in SPLITS for op in results[split]['formal']['by_operation']})
    op_splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    lines += ['', '## 按操作（含该操作的任务；精确concept / 视觉→concept）', '',
              '| 操作 | ' + ' | '.join(op_splits) + ' |', '|---|' + '---:|' * len(op_splits)]
    for op in operations:
        lines.append(f'| {op} | ' + ' | '.join(
            f"{ratio(results[s]['formal']['by_operation'].get(op))} / "
            f"{ratio(results[s]['visual_concept']['by_operation'].get(op))}" for s in op_splits) + ' |')

    sel = selections
    lines += ['', '## 选择记录', '',
              f"- 执行器：验证query损失最低于step {sel['executor']['best_step']}。",
              f"- 文本回归：验证改写token MSE最低于step {sel['text_regression']['best_step']}。",
              f"- 文本→concept：C={sel['text_concept']['C']}，验证改写向量全对"
              f"{sel['text_concept']['validation_vector_exact']:.1%}、槽位"
              f"{sel['text_concept']['validation_slot_accuracy']:.1%}。",
              f"- 视觉→token：验证损失最低于step {sel['visual_token']['best_step']}"
              f"（{sel['visual_token']['parameters']:,}参数）。",
              f"- 视觉→concept：验证损失最低于step {sel['visual_concept']['best_step']}"
              f"（{sel['visual_concept']['parameters']:,}参数）。",
              f'- 总耗时约{seconds / 60:.1f}分钟。', '',
              '## 边界', '',
              '- 规则是程序化生成的简单操作及其组合，不代表开放ARC；单seed探索性运行。',
              '- 文本是每个向量两个固定合成模板，“改写”只是第二个模板，不是自由人类语言。',
              '- 视觉入口只见过train划分出现的concept向量（额外任务也只取这些向量）；它测试从示例识别规则，'
              '但规则空间是已知的9个槽位。',
              '- 文本/视觉→concept对槽位独立预测，可能给出违反约束的向量；这类向量仍被送入执行器并如实计分。',
              '- 与VARC不同，评价时不做任何逐题训练；两者不是同一协议。', '',
              '## 复现', '',
              f'配置、模型、逐题结果：`{a.out}/`。', '', '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.concept_rule_token --visual {a.visual} '
              f'--annotations {a.annotations} --side {a.side} --dim {a.dim} --layers {a.layers} '
              f'--steps {a.steps} --visual-steps {a.visual_steps} '
              f'--extra-visual-tasks {a.extra_visual_tasks} --extra-seed {a.extra_seed} --seed {a.seed} --out {a.out} '
              f'--report {a.report}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--out', default='runs/concept_rule_token_512')
    p.add_argument('--report', default='reports/CONCEPT_RULE_TOKEN_512_ZH.md')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--text-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--text-steps', type=int, default=1000)
    p.add_argument('--text-eval-every', type=int, default=25)
    p.add_argument('--visual-dim', type=int, default=256)
    p.add_argument('--visual-pair-layers', type=int, default=3)
    p.add_argument('--visual-task-layers', type=int, default=2)
    p.add_argument('--visual-steps', type=int, default=4000)
    p.add_argument('--visual-batch', type=int, default=32)
    p.add_argument('--visual-lr', type=float, default=3e-4)
    p.add_argument('--visual-eval-every', type=int, default=250)
    p.add_argument('--extra-visual-tasks', type=int, default=0)
    p.add_argument('--extra-seed', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    main(p.parse_args())

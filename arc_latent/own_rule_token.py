"""Train an executor to consume our own configurable-width formal rule token.

The synthetic dataset has exact rule attributes and two language templates per rule.
No task ID is used.  The executor and formal encoder are trained jointly on training-task
demonstrations, selected by visual validation loss, then frozen.  A language mapper is
trained afterwards to reproduce the formal token; its checkpoint is selected only by
validation token MSE.  Test and held operation/color combinations are evaluation only.
"""
import argparse
import copy
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import joblib
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .data import PAD, canvas, load_visual, read_json, sha256, write_json
from .stage_a import grid_loss
from .visual import stack


FIELDS = ('operation', 'axis', 'selection', 'color_change')


def dataset_report_notes(visual_path, results):
    provenance_path = Path(visual_path).with_name('provenance.json')
    if not provenance_path.exists():
        return []
    provenance = read_json(provenance_path)
    names = provenance.get('rules')
    if not isinstance(names, list):
        return []
    lines = ['', '## 数据与逐规则结果', '',
             '每task有4个demonstrations和1个query。输入去重，并排除不同规则输出相同的歧义样本。'
             'axis字段同时表示镜像轴或平移方向；形式参数使用训练集类别词表的one-hot编码。', '',
             '| 规则 | test：精确规则输入 | OOD：精确规则输入 |', '|---|---:|---:|']
    for i, name in enumerate(names):
        test = results['test']['formal']['per_rule'][str(i)]
        ood = results['ood']['formal']['per_rule'][str(i)]
        lines.append(f"| {name} | {test['correct']}/{test['tasks']} | {ood['correct']}/{ood['tasks']} |")
    lines += ['', '这是固定seed的探索性运行。相对旧实验同时改变了网格尺寸、规则数及任务数量，不能单独归因于某一项改变。', '']
    return lines


def build_schema(annotations, train_ids):
    """Learn the formal vocabulary from training metadata only."""
    train = [a for a in annotations if a['task_id'] in train_ids]
    schema = {field: sorted({a['attributes'][field] for a in train}) for field in FIELDS}
    for a in annotations:
        for field in FIELDS:
            if a['attributes'][field] not in schema[field]:
                raise ValueError(f'Formal value outside train vocabulary: {field}')
    return schema


def encode_formal(annotation, schema):
    values = []
    for field in FIELDS:
        categories = schema[field]
        value = annotation['attributes'][field]
        values.extend(float(value == category) for category in categories)
    return np.array(values, dtype=np.float32)


class RuleTokenExecutor(nn.Module):
    def __init__(self, side=6, formal_dim=11, dim=128, layers=2):
        super().__init__()
        self.config = {'side': side, 'formal_dim': formal_dim, 'dim': dim, 'layers': layers}
        self.side = side
        self.formal_encoder = nn.Sequential(
            nn.Linear(formal_dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.color = nn.Embedding(11, dim)
        self.row = nn.Embedding(side, dim // 2)
        self.col = nn.Embedding(side, dim // 2)
        self.decoder = stack(dim, layers)
        self.head = nn.Linear(dim, 11)

    def position(self):
        r = self.row.weight[:, None].expand(-1, self.side, -1)
        c = self.col.weight[None].expand(self.side, -1, -1)
        return torch.cat([r, c], -1).flatten(0, 1)[None]

    def rule_token(self, formal):
        return self.formal_encoder(formal)

    def execute(self, x, token):
        pixels = self.color(x).flatten(1, 2) + self.position()
        states = self.decoder(torch.cat([token[:, None], pixels], 1))[:, 1:]
        return self.head(states).transpose(1, 2).reshape(-1, 11, self.side, self.side)

    def forward(self, x, formal):
        return self.execute(x, self.rule_token(formal))


class LanguageMapper(nn.Module):
    def __init__(self, source_dim, token_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(source_dim, token_dim), nn.GELU(),
                                 nn.Linear(token_dim, token_dim), nn.LayerNorm(token_dim))

    def forward(self, x):
        return self.net(x)


def sample_batch(rows, annotations, formal, side, batch, rng, device):
    selected = rng.choices(rows, k=batch)
    xs, ys, fs = [], [], []
    for row in selected:
        pair = rng.choice(row['train'])
        xs.append(canvas(pair['input'], side))
        ys.append(canvas(pair['output'], side))
        fs.append(formal[row['task_id']])
    return (torch.stack(xs).to(device), torch.stack(ys).to(device),
            torch.tensor(np.stack(fs), device=device))


@torch.no_grad()
def evaluate(model, rows, formal, annotations, device, token_source='formal', mapper=None,
             text_embeddings=None, wrong_tokens=None, routed_tokens=None):
    model.eval()
    if mapper is not None:
        mapper.eval()
    tasks = cells = correct_cells = exact = 0
    losses = 0.
    per_rule = defaultdict(lambda: {'correct': 0, 'tasks': 0})
    for row in rows:
        tid = row['task_id']
        ann = annotations[tid]
        f = torch.tensor(formal[tid][None], device=device)
        if token_source == 'formal':
            token = model.rule_token(f)
        elif token_source == 'wrong_rule':
            token = wrong_tokens[tid][None].to(device)
        elif token_source == 'zero':
            token = torch.zeros((1, model.config['dim']), device=device)
        elif token_source.startswith('text'):
            token = mapper(text_embeddings[token_source][tid][None].to(device))
        elif token_source.startswith('routed'):
            token = routed_tokens[token_source][tid][None].to(device)
        else:
            raise ValueError(token_source)
        task_ok = True
        for pair in row['test']:
            x = canvas(pair['input'], model.side)[None].to(device)
            y = canvas(pair['output'], model.side)[None].to(device)
            logits = model.execute(x, token)
            pred = logits.argmax(1)
            mask = y != PAD
            correct_cells += ((pred == y) & mask).sum().item()
            cells += mask.sum().item()
            task_ok &= bool((pred == y).all())
            losses += grid_loss(logits, y).item() / len(row['test'])
        tasks += 1
        exact += int(task_ok)
        rule = ann['concept_id']
        per_rule[rule]['tasks'] += 1
        per_rule[rule]['correct'] += int(task_ok)
    return {'task_exact': exact / max(tasks, 1), 'task_correct': exact, 'tasks': tasks,
            'cell_accuracy': correct_cells / max(cells, 1), 'loss': losses / max(tasks, 1),
            'per_rule': dict(per_rule)}


def encode_language(annotations, model_name):
    encoder = SentenceTransformer(model_name, device='cpu').eval().requires_grad_(False)
    first = [a['descriptions'][0] for a in annotations]
    second = [a['descriptions'][1] for a in annotations]
    with torch.no_grad():
        vectors = encoder.encode(first + second, batch_size=64, normalize_embeddings=True,
                                 convert_to_tensor=True, show_progress_bar=False).cpu()
    n = len(annotations)
    return ({a['task_id']: vectors[i] for i, a in enumerate(annotations)},
            {a['task_id']: vectors[n + i] for i, a in enumerate(annotations)},
            vectors.shape[1])


def train_language_mapper(model, rows, annotations, text_first, text_second, formal, parts,
                          device, steps, eval_every, seed):
    torch.manual_seed(seed)
    mapper = LanguageMapper(next(iter(text_first.values())).numel(), model.config['dim']).to(device)
    opt = torch.optim.AdamW(mapper.parameters(), lr=1e-3, weight_decay=.01)
    with torch.no_grad():
        targets = {tid: model.rule_token(torch.tensor(formal[tid][None], device=device))[0].detach()
                   for tid in annotations}
    train_ids = [r['task_id'] for r in parts['train']]
    val_ids = [r['task_id'] for r in parts['val']]
    x_train = torch.stack([text_first[t] for t in train_ids]).to(device)
    y_train = torch.stack([targets[t] for t in train_ids])
    x_val = torch.stack([text_second[t] for t in val_ids]).to(device)
    y_val = torch.stack([targets[t] for t in val_ids])
    best = None
    history = []
    for step in range(1, steps + 1):
        mapper.train()
        loss = F.mse_loss(mapper(x_train), y_train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps:
            mapper.eval()
            with torch.no_grad():
                val = F.mse_loss(mapper(x_val), y_val).item()
            history.append({'step': step, 'train_mse': loss.item(), 'val_paraphrase_mse': val})
            if best is None or val < best[0]:
                best = (val, step, copy.deepcopy(mapper.state_dict()))
    mapper.load_state_dict(best[2])
    mapper.eval().requires_grad_(False)
    return mapper, {'best_val_mse': best[0], 'best_step': best[1], 'history': history,
                    'parameters': sum(p.numel() for p in mapper.parameters())}


def train_language_router(annotations, text_first, text_second, parts):
    """Predict an interpretable rule ID, then route to that rule's exact learned token."""
    train_ids = [r['task_id'] for r in parts['train']]
    val_ids = [r['task_id'] for r in parts['val']]
    x_train = np.stack([text_first[t].numpy() for t in train_ids])
    y_train = np.array([annotations[t]['concept_id'] for t in train_ids])
    x_val = np.stack([text_second[t].numpy() for t in val_ids])
    y_val = np.array([annotations[t]['concept_id'] for t in val_ids])
    candidates = []
    for c in [.01, .1, 1., 10., 100.]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_val)
        accuracy = float(np.mean(model.predict(x_val) == y_val))
        loss = float(log_loss(y_val, probability, labels=model[-1].classes_))
        candidates.append((accuracy, -loss, -c, model, {'C': c, 'validation_accuracy': accuracy,
                                                        'validation_log_loss': loss}))
    _, _, _, model, selection = max(candidates, key=lambda x: x[:3])
    return model, selection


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
    rows = load_visual(a.visual)
    ann_list = read_json(a.annotations)
    annotations = {r['task_id']: r for r in ann_list}
    assert {r['task_id'] for r in rows} == set(annotations)
    parts = {s: [r for r in rows if r['split'] == s] for s in ('train', 'val', 'test', 'ood')}
    schema = build_schema(ann_list, {r['task_id'] for r in parts['train']})
    formal = {tid: encode_formal(annotations[tid], schema) for tid in annotations}
    formal_dim = len(next(iter(formal.values())))

    model = RuleTokenExecutor(a.side, formal_dim, a.dim, a.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    best = None
    visual_history = []
    for step in range(1, a.steps + 1):
        model.train()
        x, y, f = sample_batch(parts['train'], annotations, formal, a.side,
                               a.batch, rng, device)
        loss = grid_loss(model(x, f), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            val = evaluate(model, parts['val'], formal, annotations, device)
            record = {'step': step, 'train_loss': loss.item(), 'val': val}
            visual_history.append(record)
            print(record, flush=True)
            if best is None or val['loss'] < best[0]:
                best = (val['loss'], step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval().requires_grad_(False)

    text_first, text_second, text_dim = encode_language(ann_list, a.text_model)
    mapper, language_selection = train_language_mapper(
        model, rows, annotations, text_first, text_second, formal, parts, device,
        a.text_steps, a.text_eval_every, a.seed)
    router, router_selection = train_language_router(
        annotations, text_first, text_second, parts)

    with torch.no_grad():
        unique_rules = {}
        for row in parts['train']:
            tid = row['task_id']
            unique_rules.setdefault(annotations[tid]['concept_id'],
                                    model.rule_token(torch.tensor(formal[tid][None], device=device))[0].cpu())
        ordered = sorted(unique_rules)
        next_rule = {rule: ordered[(i + 1) % len(ordered)] for i, rule in enumerate(ordered)}
        wrong_tokens = {tid: unique_rules[next_rule[annotations[tid]['concept_id']]]
                        for tid in annotations}
        routed_tokens = {}
        for source, vectors in [('routed_first', text_first), ('routed_paraphrase', text_second)]:
            tids = list(annotations)
            predicted = router.predict(np.stack([vectors[t].numpy() for t in tids]))
            routed_tokens[source] = {tid: unique_rules[rule] for tid, rule in zip(tids, predicted)}

    text_embeddings = {
        'text_first': text_first,
        'text_paraphrase': text_second,
    }
    results = {}
    for split, split_rows in parts.items():
        results[split] = {}
        for source in ('formal', 'text_first', 'text_paraphrase', 'routed_first',
                       'routed_paraphrase', 'wrong_rule', 'zero'):
            results[split][source] = evaluate(
                model, split_rows, formal, annotations, device, source, mapper,
                text_embeddings, wrong_tokens, routed_tokens)
        print(split, {k: v['task_exact'] for k, v in results[split].items()}, flush=True)

    with torch.no_grad():
        token_rows = []
        for split, split_rows in parts.items():
            for row in split_rows:
                tid = row['task_id']
                gold = model.rule_token(torch.tensor(formal[tid][None], device=device))[0]
                for source, vectors in text_embeddings.items():
                    pred = mapper(vectors[tid][None].to(device))[0]
                    token_rows.append({'task_id': tid, 'split': split, 'source': source,
                                       'mse': F.mse_loss(pred, gold).item(),
                                       'cosine': F.cosine_similarity(pred[None], gold[None]).item()})

    torch.save({'model': model.state_dict(), 'config': model.config, 'schema': schema,
                'best_step': best[1]}, out / 'executor.pt')
    torch.save({'model': mapper.state_dict(), 'source_dim': text_dim, 'token_dim': a.dim,
                'selection': language_selection, 'text_model': a.text_model}, out / 'language_mapper.pt')
    joblib.dump({'model': router, 'selection': router_selection,
                 'route': 'predicted rule ID -> exact learned formal token'},
                out / 'language_router.joblib')
    write_json(out / 'results.json', results)
    write_json(out / 'token_alignment.json', token_rows)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'split_sizes': {s: len(v) for s, v in parts.items()},
        'formal_schema': schema, 'formal_dimensions': formal_dim,
        'token_dimensions': a.dim, 'language_dimensions': text_dim,
        'visual_selection': 'Checkpoint selected only by validation visual loss.',
        'language_selection': 'Checkpoint selected only by validation held-paraphrase token MSE.',
        'router_selection': router_selection,
        'no_task_id': True,
        'test_access': 'Test/OOD outputs are evaluation only; their formal rule or text is inference input.',
        'scope': 'Six synthetic known rule families; OOD is held operation x input-color combinations.',
    })
    write_json(out / 'audit.json', {
        'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
        'no_task_id_parameters': True,
        'visual_best_step': best[1], 'language_best_step': language_selection['best_step'],
        'wall_seconds': time.time() - started,
    })
    assert hashes == {p: sha256(p) for p in inputs}

    def pct(split, source):
        r = results[split][source]
        return f'{r["task_correct"]}/{r["tasks"]} ({r["task_exact"]:.2%})'

    lines = [f'# 自有{a.dim}维规则token → 视觉执行', '',
             f'不再拟合官方VARC token。本实验用完全已知的合成规则参数训练自己的{a.dim}维token和执行器；'
             '模型没有task ID。执行器冻结后，冻结MiniLM描述向量通过小MLP映射到同一token空间。', '',
             f'网格为{a.side}×{a.side}，共{len(unique_rules)}类规则，形式编码为{formal_dim}维。'
             '每类有两个固定英文模板；第一个训练语言映射，第二个用于验证选参与改写评价，因此不是独立未见文本测试。', '',
             '| 划分 | 形式参数token | 连续回归：第一描述 | 连续回归：改写 | 规则路由：第一描述 | 规则路由：改写 | 错误规则token | 零token |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in ('train', 'val', 'test', 'ood'):
        lines.append('| ' + split + ' | ' + ' | '.join(pct(split, s) for s in
                     ('formal', 'text_first', 'text_paraphrase', 'routed_first',
                      'routed_paraphrase', 'wrong_rule', 'zero')) + ' |')
    lines += ['', f'视觉checkpoint按验证损失选择于step {best[1]}；语言mapper按验证改写token MSE选择于'
              f'step {language_selection["best_step"]}。', '',
              f'语言规则路由器按验证改写准确率/交叉熵选择C={router_selection["C"]}，'
              f'验证规则准确率{router_selection["validation_accuracy"]:.2%}。', '',
              '## 边界', '',
              f'- 这是{len(unique_rules)}种已知、简单、程序化生成的规则，不代表开放ARC。',
              '- OOD只是不曾训练的规则×输入颜色组合，不是未见规则族。',
              '- 文本是合成模板，不是自由人类语言；改写也只有每类一个固定模板。',
              '- 成功支持“共同训练后，人类可指定规则可以控制自有token执行器”，不能外推到官方VARC token。', '']
    lines += dataset_report_notes(a.visual, results)
    lines += ['', '## 复现', '',
              f'数据：`{a.visual}`；配置、模型和结果：`{a.out}/`。', '',
              '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.own_rule_token --visual {a.visual} --annotations {a.annotations} '
              f'--side {a.side} --dim {a.dim} --layers {a.layers} --steps {a.steps} --batch {a.batch} --lr {a.lr} '
              f'--seed {a.seed} --out {a.out} --report {a.report}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Completed own-token experiment in', round(time.time() - started, 1), 'seconds', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--visual', default='data/synthetic/visual.json')
    p.add_argument('--annotations', default='data/synthetic/annotations.json')
    p.add_argument('--out', default='runs/own_rule_token')
    p.add_argument('--report', default='reports/OWN_RULE_TOKEN_ZH.md')
    p.add_argument('--side', type=int, default=6)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--text-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--text-steps', type=int, default=1000)
    p.add_argument('--text-eval-every', type=int, default=25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    main(p.parse_args())

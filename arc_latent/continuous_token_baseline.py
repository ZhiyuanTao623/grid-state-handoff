"""Stronger continuous text/visual -> token baselines against a frozen concept executor.

Reuses the executor, concept encoder, extra visual training tasks and text templates of a
``concept_rule_token`` run. For both frontends (frozen MiniLM text embeddings; demonstration
encoder) it trains one head per loss:

- ``mse``: MSE to the exact concept token;
- ``cosine``: 1 - cosine; at inference the direction is rescaled to the mean train token norm;
- ``mse_cos_exec``: MSE + (1 - cosine) + execution loss through the frozen executor;
- ``infonce``: contrastive over the unique train-vector tokens (temperature ``tau``);
  inference snaps to the most similar codebook token.

Every head is selected on validation execution accuracy (then query loss). Raw, rescaled
and snapped variants plus collapse diagnostics are reported for all heads.
"""
import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .concept_rule_token import (DemoEncoder, encode_demos, execute, load_rows, onehot_slots,
                                 summarize, tensor_cache, tokens_for)
from .data import read_json, sha256, write_json
from .own_rule_token import LanguageMapper, RuleTokenExecutor, encode_language
from .stage_a import grid_loss

LOSSES = ('mse', 'cosine', 'mse_cos_exec', 'infonce')
EVAL_SPLITS = ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth')
INPUTS = {'text': ('first', 'paraphrase'), 'visual': ('demos',)}
LOSS_LABELS = {'mse': 'MSE', 'cosine': 'Cosine', 'mse_cos_exec': 'MSE+Cos+执行损失',
               'infonce': 'InfoNCE（吸附）'}


def primary_inference(loss, pred, codebook, mean_norm):
    if loss == 'cosine':
        return F.normalize(pred, dim=-1) * mean_norm
    if loss == 'infonce':
        return snap(pred, codebook)[0]
    return pred


def snap(pred, codebook):
    index = (F.normalize(pred, dim=-1) @ F.normalize(codebook, dim=-1).T).argmax(1)
    return codebook[index], index


def loss_value(loss, pred, target, labels, codebook, tau, executed=None):
    """``executed`` is ``(logits, targets)`` from the frozen executor when the loss needs it."""
    if loss == 'mse':
        return F.mse_loss(pred, target)
    if loss == 'cosine':
        return 1 - F.cosine_similarity(pred, target).mean()
    if loss == 'mse_cos_exec':
        return (F.mse_loss(pred, target) + 1 - F.cosine_similarity(pred, target).mean()
                + grid_loss(*executed))
    if loss == 'infonce':
        logits = F.normalize(pred, dim=-1) @ F.normalize(codebook, dim=-1).T / tau
        return F.cross_entropy(logits, labels)
    raise ValueError(loss)


def collapse_diagnostics(pred, gold):
    pred_n = F.normalize(pred, dim=-1)
    n = len(pred)
    off = ~torch.eye(n, dtype=torch.bool, device=pred.device)
    return {'token_mse': F.mse_loss(pred, gold).item(),
            'token_cosine': F.cosine_similarity(pred, gold).mean().item(),
            'variance_ratio': (pred.var(0).sum() / gold.var(0).sum()).item(),
            'norm_ratio': (pred.norm(dim=-1).mean() / gold.norm(dim=-1).mean()).item(),
            'pred_pairwise_cosine': (pred_n @ pred_n.T)[off].mean().item() if n > 1 else float('nan'),
            'gold_pairwise_cosine': (F.normalize(gold, dim=-1) @ F.normalize(gold, dim=-1).T)[off].mean().item()
            if n > 1 else float('nan')}


class Setup:
    def __init__(self, a, device):
        run = Path(a.source_run)
        self.run_args = read_json(run / 'protocol.json')['args']
        self.visual, self.annotations_path = self.run_args['visual'], self.run_args['annotations']
        self.inputs = [self.visual, self.annotations_path, str(run / 'executor.pt'),
                       str(run / 'per_task.json'), str(run / 'extra_visual_train.pt')]
        self.hashes = {p: sha256(p) for p in self.inputs if Path(p).exists()}
        ann_list = read_json(self.annotations_path)
        self.annotations = {r['task_id']: r for r in ann_list}
        rows = load_rows(self.visual, self.annotations)
        self.parts = {s: [r['task_id'] for r in rows if r['split'] == s]
                      for s in ('train',) + EVAL_SPLITS}
        checkpoint = torch.load(run / 'executor.pt', map_location=device, weights_only=False)
        self.executor = RuleTokenExecutor(**checkpoint['config']).to(device)
        self.executor.load_state_dict(checkpoint['model'])
        self.executor.eval().requires_grad_(False)
        self.side, self.dim = self.executor.side, self.executor.config['dim']
        self.cache = tensor_cache(rows, self.side)
        self.vectors = {t: tuple(self.annotations[t]['concept_vector']) for t in self.annotations}
        self.extra_ids = []
        extra_path = run / 'extra_visual_train.pt'
        if extra_path.exists():
            extra = torch.load(extra_path, map_location='cpu', weights_only=False)
            for i in range(len(extra['vectors'])):
                tid = f'extra{i:06d}'
                self.cache[tid] = {'x': extra['x'][i], 'y': extra['y'][i]}
                self.vectors[tid] = tuple(int(v) for v in extra['vectors'][i])
                self.extra_ids.append(tid)
        ids = list(self.vectors)
        tokens = tokens_for(self.executor, onehot_slots([self.vectors[t] for t in ids]), device)
        self.gold = dict(zip(ids, tokens))
        self.code_vectors = sorted({self.vectors[t] for t in self.parts['train']})
        self.code_index = {v: i for i, v in enumerate(self.code_vectors)}
        self.codebook = tokens_for(self.executor, onehot_slots(self.code_vectors), device)
        self.mean_norm = torch.stack([self.gold[t] for t in self.parts['train']]).norm(dim=-1).mean()
        first, second, self.text_dim = encode_language(ann_list, a.text_model)
        self.text = {'first': first, 'paraphrase': second}
        self.ours = {r['task_id']: r for r in read_json(run / 'per_task.json')}


@torch.no_grad()
def predict(kind, net, s, ids, source, device, batch=512):
    if kind == 'visual':
        return encode_demos(net, ids, s.cache, device)[0]
    net.eval()
    x = torch.stack([s.text[source][t] for t in ids])
    return torch.cat([net(x[i:i + batch].to(device)) for i in range(0, len(ids), batch)])


def validate(kind, loss, net, s, device):
    ids = s.parts['val']
    source = 'paraphrase' if kind == 'text' else 'demos'
    tokens = primary_inference(loss, predict(kind, net, s, ids, source, device), s.codebook, s.mean_norm)
    correct, query_loss = execute(s.executor, ids, s.cache, tokens, device)
    return (sum(correct) / len(correct), -query_loss)


def train_head(kind, loss, s, a, device, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if kind == 'text':
        net = LanguageMapper(s.text_dim, s.dim).to(device)
        steps, batch, lr, every = a.text_steps, a.text_batch, a.text_lr, a.text_eval_every
        pool = s.parts['train']
    else:
        net = DemoEncoder(s.side, a.visual_dim, a.visual_pair_layers, a.visual_task_layers, s.dim).to(device)
        steps, batch, lr, every = a.visual_steps, a.visual_batch, a.visual_lr, a.visual_eval_every
        pool = s.parts['train'] + s.extra_ids
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
    best, history = None, []
    for step in range(1, steps + 1):
        net.train()
        ids = rng.choices(pool, k=batch)
        pick = torch.tensor([rng.randrange(4) for _ in ids], device=device)
        rows = torch.arange(len(ids), device=device)
        if kind == 'text':
            pred = net(torch.stack([s.text['first'][t] for t in ids]).to(device))
            xs = torch.stack([s.cache[t]['x'] for t in ids]).long().to(device)
            ys = torch.stack([s.cache[t]['y'] for t in ids]).long().to(device)
        else:
            orders = [rng.sample(range(4), 4) for _ in ids]
            xs = torch.stack([s.cache[t]['x'][o] for t, o in zip(ids, orders)]).long().to(device)
            ys = torch.stack([s.cache[t]['y'][o] for t, o in zip(ids, orders)]).long().to(device)
            pred = net(xs, ys)[0]
        executed = None
        if loss == 'mse_cos_exec':
            executed = (s.executor.execute(xs[rows, pick], pred), ys[rows, pick])
        value = loss_value(loss, pred, torch.stack([s.gold[t] for t in ids]),
                           torch.tensor([s.code_index[s.vectors[t]] for t in ids], device=device),
                           s.codebook, a.tau, executed)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step % every == 0 or step == steps:
            score = validate(kind, loss, net, s, device)
            history.append({'step': step, 'train_loss': value.item(), 'val_task_exact': score[0],
                            'val_query_loss': -score[1]})
            print(f'{kind}/{loss}', history[-1], flush=True)
            if best is None or score > best[0]:
                best = (score, step, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[2])
    net.eval().requires_grad_(False)
    return net, {'best_step': best[1], 'best_val_task_exact': best[0][0], 'history': history,
                 'parameters': sum(p.numel() for p in net.parameters())}


@torch.no_grad()
def evaluate_head(kind, loss, net, s, device):
    out = {}
    for source in INPUTS[kind]:
        for split in EVAL_SPLITS:
            ids = s.parts[split]
            pred = predict(kind, net, s, ids, source, device)
            gold = torch.stack([s.gold[t] for t in ids])
            snapped, index = snap(pred, s.codebook)
            variants = {'raw': pred, 'rescaled': F.normalize(pred, dim=-1) * s.mean_norm, 'snapped': snapped}
            correct = {k: execute(s.executor, ids, s.cache, v, device)[0] for k, v in variants.items()}
            primary = {'cosine': 'rescaled', 'infonce': 'snapped'}.get(loss, 'raw')
            entry = summarize(correct[primary], ids, s.annotations)
            entry.update({f'{k}_task_exact': sum(v) / len(v) for k, v in correct.items()})
            entry['primary_inference'] = primary
            in_book = [i for i, t in enumerate(ids) if s.vectors[t] in s.code_index]
            entry['gold_in_codebook'] = len(in_book)
            entry['nearest_codebook_correct'] = (float(np.mean([
                int(index[i]) == s.code_index[s.vectors[ids[i]]] for i in in_book])) if in_book else None)
            entry.update(collapse_diagnostics(pred, gold))
            out[f'{kind}:{loss}:{source}|{split}'] = entry
    return out


def main(a):
    started = time.time()
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = Setup(a, device)
    partial = out / 'results_partial.json'
    results = read_json(partial) if a.resume and partial.exists() else {}
    selections = read_json(out / 'selections_partial.json') if a.resume and (out / 'selections_partial.json').exists() else {}
    for k, kind in enumerate(a.kinds):
        for j, loss in enumerate(a.losses):
            key = f'{kind}:{loss}'
            if key in selections:
                continue
            t0 = time.time()
            net, selection = train_head(kind, loss, s, a, device, a.seed * 100 + k * 10 + j)
            results.update(evaluate_head(kind, loss, net, s, device))
            selection['seconds'] = time.time() - t0
            selections[key] = selection
            torch.save({'model': net.state_dict(), 'kind': kind, 'loss': loss, 'selection': selection},
                       out / f'{kind}_{loss}.pt')
            write_json(partial, results)
            write_json(out / 'selections_partial.json', selections)
            print(key, {sp: round(results[f'{key}:{INPUTS[kind][0]}|{sp}']['task_exact'], 3)
                        for sp in EVAL_SPLITS}, flush=True)
            del net
            torch.cuda.empty_cache()

    for split in EVAL_SPLITS:
        ids = s.parts[split]
        for name in ('formal', 'text_concept_first', 'text_concept_paraphrase', 'visual_concept',
                     'text_regression_first', 'text_regression_paraphrase', 'visual_token'):
            results[f'original:{name}|{split}'] = summarize([s.ours[t]['correct'][name] for t in ids],
                                                            ids, s.annotations)
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'source_run_args': s.run_args, 'hashes': s.hashes,
        'codebook_vectors': len(s.code_vectors), 'extra_visual_tasks': len(s.extra_ids),
        'selections': selections,
        'selection_rule': 'Each head: validation execution accuracy of its primary inference, then '
                          'validation query loss (text validation uses the paraphrase template).',
        'primary_inference': {'mse': 'raw', 'mse_cos_exec': 'raw', 'cosine': 'rescaled to mean train token norm',
                              'infonce': 'snap to most similar train-vector token'}})
    write_json(out / 'audit.json', {
        'input_hashes_unchanged': s.hashes == {p: sha256(p) for p in s.hashes},
        'executor_frozen': True, 'query_outputs_used_for_training': False,
        'wall_seconds_this_invocation': time.time() - started})
    assert s.hashes == {p: sha256(p) for p in s.hashes}
    write_report(a, results, selections, s)
    print('Completed continuous token baselines in', round(time.time() - started, 1), 'seconds')


def write_report(a, results, selections, s):
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    pct = lambda e: f"{e['correct']}/{e['tasks']} ({e['task_exact']:.1%})"
    rows = [('原离散：精确concept', 'original:formal'),
            ('原离散：文本→concept（第一描述）', 'original:text_concept_first'),
            ('原离散：文本→concept（改写）', 'original:text_concept_paraphrase'),
            ('原离散：视觉→concept', 'original:visual_concept'),
            ('原连续：文本MSE（第一描述）', 'original:text_regression_first'),
            ('原连续：视觉MSE+执行损失', 'original:visual_token')]
    for kind in a.kinds:
        for loss in a.losses:
            for source in INPUTS[kind]:
                name = {'first': '第一描述', 'paraphrase': '改写', 'demos': '示例'}[source]
                rows.append((f"新连续：{'文本' if kind == 'text' else '视觉'} {LOSS_LABELS[loss]}（{name}）",
                             f'{kind}:{loss}:{source}'))
    lines = ['# 更强的连续token基线：文本/视觉 → 连续token → 冻结执行器', '',
             f'复用`{a.source_run}`冻结的执行器、concept编码器与额外视觉训练任务，只训练入口头部。'
             '四种损失：MSE；Cosine（推理时把方向缩放到训练token平均范数）；MSE＋Cosine＋经冻结执行器的执行损失；'
             f'InfoNCE（与train中{len(s.code_vectors)}个不同concept向量的精确token对比，τ={a.tau}，推理时吸附到最相似的token）。'
             '每个头都按验证集主推理方式的执行正确率（其次query损失）选checkpoint；文本在验证集上用改写模板。', '',
             f'文本头：{a.text_steps}步、batch {a.text_batch}；视觉头：{a.visual_steps}步、batch {a.visual_batch}，'
             f'训练池为train任务＋{len(s.extra_ids)}个额外任务（与原run相同）。seed {a.seed}。', '',
             '## 整题成功（主推理方式）', '', '| 入口 | ' + ' | '.join(splits) + ' |', '|---|' + '---:|' * len(splits)]
    for label, key in rows:
        if f'{key}|test' in results:
            lines.append(f'| {label} | ' + ' | '.join(pct(results[f'{key}|{sp}']) for sp in splits) + ' |')

    lines += ['', '## 诊断（test）', '',
              '原始/缩放/吸附：同一预测的三种推理方式的整题成功率。最近邻正确：预测token在train token表中最相似的是否为正确token。'
              '方差比<1且两两余弦明显高于精确token，表示向均值塌缩。', '',
              '| 入口 | 原始 | 缩放 | 吸附 | 最近邻正确 | 余弦 | 方差比 | 范数比 | 预测两两余弦 | 精确两两余弦 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, key in rows:
        e = results.get(f'{key}|test')
        if e and 'raw_task_exact' in e:
            lines.append(f"| {label} | {e['raw_task_exact']:.1%} | {e['rescaled_task_exact']:.1%} | "
                         f"{e['snapped_task_exact']:.1%} | {e['nearest_codebook_correct']:.1%} | "
                         f"{e['token_cosine']:.3f} | {e['variance_ratio']:.3f} | {e['norm_ratio']:.3f} | "
                         f"{e['pred_pairwise_cosine']:.3f} | {e['gold_pairwise_cosine']:.3f} |")

    lines += ['', '## OOD上的吸附上限', '',
              'OOD向量不在train token表中（`gold_in_codebook`=0），吸附/InfoNCE只能选出某个已见向量的token，'
              '原则上无法表达未见组合；离散concept编码器则可以直接组合出新向量。', '',
              '## 选择记录', '', '| 头 | 最佳step | 验证整题成功 | 参数量 | 用时 |', '|---|---:|---:|---:|---:|']
    for key, sel in selections.items():
        lines.append(f"| {key} | {sel['best_step']} | {sel['best_val_task_exact']:.1%} | "
                     f"{sel['parameters']:,} | {sel['seconds'] / 60:.1f}分 |")
    lines += ['', '## 为什么不做Diffusion / Flow Matching', '',
              '本数据中每个concept向量唯一决定一个token，给定示例或描述时目标token是单峰、确定的；'
              '生成式建模针对多模态目标分布，这里不提供点估计之外的信息。', '',
              '## 复现', '', '```powershell',
              f'.venv/Scripts/python.exe -m arc_latent.continuous_token_baseline --source-run {a.source_run} '
              f'--seed {a.seed} --out {a.out} --report {a.report}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', default='runs/concept_rule_token_512_l4_extra20k')
    p.add_argument('--out', default='runs/continuous_token_baseline_512')
    p.add_argument('--report', default='reports/CONTINUOUS_TOKEN_BASELINE_512_ZH.md')
    p.add_argument('--kinds', nargs='+', default=['text', 'visual'])
    p.add_argument('--losses', nargs='+', default=list(LOSSES))
    p.add_argument('--tau', type=float, default=.07)
    p.add_argument('--text-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--text-steps', type=int, default=3000)
    p.add_argument('--text-batch', type=int, default=256)
    p.add_argument('--text-lr', type=float, default=1e-3)
    p.add_argument('--text-eval-every', type=int, default=100)
    p.add_argument('--visual-dim', type=int, default=256)
    p.add_argument('--visual-pair-layers', type=int, default=3)
    p.add_argument('--visual-task-layers', type=int, default=2)
    p.add_argument('--visual-steps', type=int, default=10000)
    p.add_argument('--visual-batch', type=int, default=32)
    p.add_argument('--visual-lr', type=float, default=3e-4)
    p.add_argument('--visual-eval-every', type=int, default=500)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    main(parser().parse_args())

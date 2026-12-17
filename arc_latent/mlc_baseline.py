"""MLC / Compositional-ARC style baselines: infer the transformation from demonstrations, then apply it.

These models never see a concept vector. Each episode is four demonstrations plus a query input, and the
only training signal is the query output grid, so the transformation has to be inferred in context - the
meta-learning-for-compositionality setting, transplanted onto our v1 data so the numbers sit next to the
concept-driven executors.

Two architectures:

- ``token``: the existing ``DemoEncoder`` produces one 512-d task token which drives the *same*
  ``RuleTokenExecutor`` the concept models use. Architecture-matched: the only difference from the
  single-shot concept executor is where the token comes from.
- ``crossattn``: no bottleneck. Every demonstration cell stays a token and the query cells cross-attend to
  all of them, which is the fuller encoder-decoder form of the external method.

Training episodes come from the train split (three demonstrations as support, the fourth held out as the
query) and from the cached extra tasks of a ``concept_rule_token`` run, which are generated from training
vectors only and share no input grid with any evaluation task. Evaluation uses all four demonstrations and
the real query. Checkpoints are selected on validation query loss; no per-task test-time training.
"""
import argparse
import copy
import random
import time
from pathlib import Path

import torch
from torch import nn

from .concept_rule_token import SPLITS, DemoEncoder, load_rows, summarize
from .data import canvas, episode_batch, read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor
from .stage_a import grid_loss
from .visual import stack

ARCHITECTURES = ('token', 'crossattn')
NUM_CLASSES = 11
DEMOS = 4


class MLCTokenModel(nn.Module):
    """Demonstrations -> one task token -> the executor used by the concept models."""

    def __init__(self, side=14, dim=512, layers=4, encoder_dim=256, pair_layers=3, task_layers=2):
        super().__init__()
        self.config = {'side': side, 'dim': dim, 'layers': layers, 'encoder_dim': encoder_dim,
                       'pair_layers': pair_layers, 'task_layers': task_layers}
        self.side = side
        self.encoder = DemoEncoder(side, encoder_dim, pair_layers, task_layers, dim)
        # formal_dim=1: the concept path of the executor is unused here, the token comes from the demos.
        self.executor = RuleTokenExecutor(side, 1, dim, layers)

    def forward(self, xs, ys, x):
        token, _ = self.encoder(xs, ys)
        return self.executor.execute(x, token)


class MLCCrossAttnModel(nn.Module):
    """No task-token bottleneck: query cells cross-attend to every demonstration cell."""

    def __init__(self, side=14, dim=512, layers=4, encoder_layers=2, heads=4, max_demos=DEMOS):
        super().__init__()
        self.config = {'side': side, 'dim': dim, 'layers': layers, 'encoder_layers': encoder_layers,
                       'heads': heads, 'max_demos': max_demos}
        self.side = side
        self.color = nn.Embedding(NUM_CLASSES, dim)
        self.row = nn.Embedding(side, dim // 2)
        self.col = nn.Embedding(side, dim // 2)
        self.pair = nn.Linear(dim * 2, dim)
        self.demo_index = nn.Embedding(max_demos, dim)
        self.encoder = stack(dim, encoder_layers)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            dim, heads, dim * 4, dropout=0., activation='gelu', batch_first=True, norm_first=True), layers)
        self.head = nn.Linear(dim, NUM_CLASSES)

    def position(self):
        r = self.row.weight[:, None].expand(-1, self.side, -1)
        c = self.col.weight[None].expand(self.side, -1, -1)
        return torch.cat([r, c], -1).flatten(0, 1)[None]

    def memory(self, xs, ys):
        """One token per demonstration cell: (batch, demos * side^2, dim)."""
        b, k = xs.shape[:2]
        cells = self.pair(torch.cat([self.color(xs), self.color(ys)], -1))
        cells = cells.reshape(b * k, self.side * self.side, -1) + self.position()
        cells = self.encoder(cells).view(b, k, self.side * self.side, -1)
        return (cells + self.demo_index.weight[:k][None, :, None]).flatten(1, 2)

    def forward(self, xs, ys, x):
        pixels = self.color(x).flatten(1, 2) + self.position()
        states = self.decoder(pixels, self.memory(xs, ys))
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


MODELS = {'token': MLCTokenModel, 'crossattn': MLCCrossAttnModel}


def load_extra_tasks(path):
    """Cached demonstration-only tasks built from training vectors (``concept_rule_token``)."""
    if not path or not Path(path).exists():
        return None
    cache = torch.load(path, map_location='cpu', weights_only=False)
    return {'x': cache['x'], 'y': cache['y'], 'vectors': cache['vectors'], 'info': cache['info']}


def extra_episode(extra, count, support, rng, device):
    """Episodes from the cache: one demonstration is held out as the query."""
    index = torch.tensor([rng.randrange(len(extra['x'])) for _ in range(count)])
    xs, ys = extra['x'][index].long(), extra['y'][index].long()
    order = [rng.sample(range(DEMOS), DEMOS) for _ in range(count)]
    query = torch.tensor([o[0] for o in order])
    keep = torch.tensor([o[1:1 + support] for o in order])
    rows = torch.arange(count)[:, None]
    return (xs[rows, keep].to(device), ys[rows, keep].to(device),
            xs[rows[:, 0], query].to(device), ys[rows[:, 0], query].to(device))


def training_batch(rows, extra, a, rng, device):
    """Half the episodes from the train split, half from the cache when it is available."""
    from_cache = int(a.batch * a.extra_fraction) if extra else 0
    parts = []
    if a.batch - from_cache:
        parts.append(episode_batch(rng.choices(rows, k=a.batch - from_cache), a.side, a.support, rng, device))
    if from_cache:
        parts.append(extra_episode(extra, from_cache, a.support, rng, device))
    return tuple(torch.cat([p[i] for p in parts]) for i in range(4))


def eval_tensors(rows, side, device):
    xs = torch.stack([torch.stack([canvas(p['input'], side) for p in r['train']]) for r in rows])
    ys = torch.stack([torch.stack([canvas(p['output'], side) for p in r['train']]) for r in rows])
    x = torch.stack([canvas(r['test'][0]['input'], side) for r in rows])
    y = torch.stack([canvas(r['test'][0]['output'], side) for r in rows])
    return tuple(t.to(device) for t in (xs, ys, x, y))


@torch.no_grad()
def evaluate(model, rows, side, device, batch=64):
    """Task-exact correctness on the real query of every task (all four demonstrations as support)."""
    model.eval()
    correct, total = {}, 0.
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        xs, ys, x, y = eval_tensors(chunk, side, device)
        logits = model(xs, ys, x)
        total += grid_loss(logits, y).item() * len(chunk)
        hit = (logits.argmax(1) == y).flatten(1).all(1)
        correct.update({r['task_id']: bool(v) for r, v in zip(chunk, hit.tolist())})
    return correct, total / max(len(rows), 1)


def run_train(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_root) / f'mlc_{a.architecture}_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    inputs = [a.visual, a.annotations]
    hashes = {p: sha256(p) for p in inputs}
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    parts = {s: [r for r in rows if r['split'] == s] for s in SPLITS}
    extra = load_extra_tasks(a.extra_tasks)

    model = MODELS[a.architecture](a.side, a.dim, a.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    best, history = None, []
    for step in range(1, a.steps + 1):
        model.train()
        xs, ys, x, y = training_batch(parts['train'], extra, a, rng, device)
        loss = grid_loss(model(xs, ys, x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            _, val_loss = evaluate(model, parts['val'], a.side, device)
            history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val_loss})
            print(a.architecture, history[-1], flush=True)
            if best is None or val_loss < best[0]:
                best = (val_loss, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval().requires_grad_(False)

    results = {}
    for split in ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth'):
        ids = [r['task_id'] for r in parts[split]]
        correct, _ = evaluate(model, parts[split], a.side, device)
        results[split] = summarize([correct[t] for t in ids], ids, annotations)
        print(split, round(results[split]['task_exact'], 3), flush=True)

    torch.save({'model': model.state_dict(), 'config': model.config, 'architecture': a.architecture,
                'best_step': best[1]}, out / 'model.pt')
    write_json(out / 'results.json', results)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'architecture': a.architecture, 'best_step': best[1],
        'best_val_loss': best[0], 'history': history, 'parameters': sum(p.numel() for p in model.parameters()),
        'train_tasks': len(parts['train']), 'extra_tasks': 0 if not extra else len(extra['x']),
        'extra_task_info': None if not extra else extra['info'],
        'concept_labels_used': False, 'test_time_training': False,
        'support_demonstrations': {'train': a.support, 'evaluation': DEMOS},
        'selection': 'validation query grid loss'})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'query_outputs_used_for_training': False,
                                    'wall_seconds': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    print('Completed mlc', a.architecture, 'in', round(time.time() - started, 1), 'seconds')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture', choices=ARCHITECTURES, default='token')
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--extra-tasks', default='runs/concept_rule_token_512_l4_extra20k/extra_visual_train.pt')
    p.add_argument('--extra-fraction', type=float, default=.5)
    p.add_argument('--out-root', default='runs/mlc_baseline')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--support', type=int, default=3)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    run_train(parser().parse_args())

"""Position-wise probes for the two executors in the primary state-interface comparison.

The probe reads the pixel states after the first primitive-aligned block.  It compares the latent
handoff executor with the grid-state executor using identical data, readout, optimization, and seeds.
The linear readout is shared across canvas positions and therefore cannot move information spatially.
"""
import argparse
from pathlib import Path

import torch

from .data import write_json
from .state_probe import grid_scores, train_probe
from .stepwise_executor import (NUM_CLASSES, build_steps, limited, load_executors,
                                load_split_data, onehot_slots)


SOURCES = {
    'latent_h1': 'segmented_latent',
    'grid_state_first': 'stepwise_final',
}


def prefix_samples(data, tids, indices):
    return [(tid, index) for tid in tids if len(data[tid]['steps']) >= 2 for index in indices]


@torch.no_grad()
def collect(executors, data, samples, device, batch=64):
    """Collect final-layer H1, the reference intermediate grid, and a nontriviality mask."""
    model = executors[0]
    features, targets, informative = [], [], []
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        chains = [data[tid]['demos'][index] if index < 4 else data[tid]['query']
                  for tid, index in chunk]
        x0 = torch.stack([chain[0] for chain in chains]).to(device)
        x1 = torch.stack([chain[1] for chain in chains])
        final = torch.stack([chain[-1] for chain in chains])
        first_steps = [data[tid]['steps'][0] for tid, _ in chunk]
        token = model.rule_token(onehot_slots(first_steps).to(device))
        pixels = model.color(x0).flatten(1, 2) + model.position()
        h1 = model.decoder(torch.cat([token[:, None], pixels], 1))[:, 1:]
        features.append(h1.half().cpu())
        targets.append(x1.flatten(1))
        informative.append(~((x1 == x0.cpu()).flatten(1).all(1)
                             | (x1 == final).flatten(1).all(1)))
    return torch.cat(features), torch.cat(targets), torch.cat(informative)


@torch.no_grad()
def native_head_score(executors, features, targets, mask, device, side, batch=256):
    """Exact x1 decoding through the executor's own shared color head, without fitting a probe."""
    model = executors[0]
    exact = total = 0
    for start in range(0, len(features), batch):
        keep = mask[start:start + batch]
        if not keep.any():
            continue
        h = features[start:start + batch][keep].to(device).float()
        y = targets[start:start + batch][keep].to(device)
        pred = model.head(h).argmax(-1)
        exact += int((pred == y).all(1).sum())
        total += len(y)
    return {'exact': exact / max(total, 1), 'grids': total}


def run(a):
    device = torch.device(a.device)
    annotations, rows, _, parts = load_split_data(a)
    data = build_steps(rows, annotations, a.side)
    split_names = ('train', 'val', 'test', 'ood_pair', 'ood_depth')
    ids = {name: limited(parts[name], a) for name in split_names}
    train_ids = [tid for tid in ids['train'] if len(data[tid]['steps']) >= 2][:a.probe_tasks]
    val_ids = [tid for tid in ids['val'] if len(data[tid]['steps']) >= 2][:max(a.probe_tasks // 4, 1)]
    samples = {
        'train': prefix_samples(data, train_ids, range(4)),
        'val': prefix_samples(data, val_ids, [4]),
        'test': prefix_samples(data, ids['test'], [4]),
        'pair': prefix_samples(data, ids['ood_pair'], [4]),
        'depth': prefix_samples(data, ids['ood_depth'], [4]),
    }
    results = {'samples': {name: len(items) for name, items in samples.items()}, 'sources': {}}
    for seed in a.seeds:
        for source, variant in SOURCES.items():
            checkpoint = Path(a.executor_root) / f'{variant}_seed{seed}' / 'executor.pt'
            executors = load_executors(checkpoint, device)
            packed = {name: collect(executors, data, items, device, a.batch)
                      for name, items in samples.items()}
            train_f, train_y, train_mask = packed['train']
            val_f, val_y, val_mask = packed['val']
            probe = train_probe(train_f[train_mask].flatten(0, 1), train_y[train_mask].flatten(),
                                val_f[val_mask].flatten(0, 1), val_y[val_mask].flatten(),
                                NUM_CLASSES, device, a.probe_steps)
            entry = {}
            for split, (features, targets, mask) in packed.items():
                entry[split] = {
                    'linear_probe': grid_scores(probe, features, targets, mask, device, a.side),
                    'native_head': native_head_score(executors, features, targets, mask,
                                                     device, a.side),
                }
            results['sources'][f'{source}|{seed}'] = entry
            print(seed, source, {split: round(entry[split]['linear_probe']['exact'], 3)
                                 for split in ('test', 'pair', 'depth')}, flush=True)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, results)
    print('Wrote', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    parser.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    parser.add_argument('--executor-root', default='runs/stepwise_executor')
    parser.add_argument('--output', default='runs/latent_interface_probe/results.json')
    parser.add_argument('--side', type=int, default=14)
    parser.add_argument('--probe-tasks', type=int, default=300)
    parser.add_argument('--probe-steps', type=int, default=400)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--max-tasks-per-split', type=int, default=0)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()

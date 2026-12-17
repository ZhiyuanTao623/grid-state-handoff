"""Strict visual schema. This module contains no language supervision."""
import hashlib
import json
import random
from pathlib import Path

import torch

PAD = 10  # distinct from ARC black/background (0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_visual(path):
    rows = read_json(path)
    ids = set()
    for r in rows:
        if set(r) != {"task_id", "split", "train", "test"}:
            raise ValueError("Visual records must contain only task_id/split/train/test")
        if r["task_id"] in ids or r["split"] not in {"train", "val", "test", "ood"}:
            raise ValueError("Duplicate ID or invalid split")
        ids.add(r["task_id"])
        if len(r["train"]) < 2:
            raise ValueError("At least two demonstrations needed for leave-one-out training")
        for pair in r["train"] + r["test"]:
            if set(pair) != {"input", "output"}:
                raise ValueError("Expected grid input/output only")
            for grid in pair.values():
                if not grid or not grid[0] or len(grid) > 30 or len(grid[0]) > 30:
                    raise ValueError("Invalid ARC dimensions")
                if any(len(row) != len(grid[0]) for row in grid):
                    raise ValueError("Ragged grid")
                if any(type(c) is not int or not 0 <= c < 10 for row in grid for c in row):
                    raise ValueError("Invalid ARC color")
    return rows


def canvas(grid, side):
    x = torch.full((side, side), PAD, dtype=torch.long)
    h, w = len(grid), len(grid[0])
    if max(h, w) > side:
        raise ValueError("Grid exceeds configured canvas; never silently crop")
    x[:h, :w] = torch.tensor(grid)
    return x


def episode_batch(rows, side, k, rng, device, training=True):
    xs, ys, queries, targets = [], [], [], []
    for row in rows:
        demos = row["train"]
        if training:
            q = rng.randrange(len(demos))
            query = demos[q]
            support = [p for i, p in enumerate(demos) if i != q]
        else:
            query = row["test"][0]
            support = demos
        chosen = rng.sample(support, min(k, len(support)))
        # Repeat only to fill a fixed-size batch; extraction averages every unique demo.
        chosen += [chosen[i % len(chosen)] for i in range(k - len(chosen))]
        xs.append(torch.stack([canvas(p["input"], side) for p in chosen]))
        ys.append(torch.stack([canvas(p["output"], side) for p in chosen]))
        queries.append(canvas(query["input"], side))
        targets.append(canvas(query["output"], side))
    return tuple(torch.stack(t).to(device) for t in (xs, ys, queries, targets))

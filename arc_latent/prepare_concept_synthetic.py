"""Composable integer-concept encoding of the large synthetic ARC rules.

Every rule of ``prepare_large_synthetic`` becomes a vector of integer concept
slots, where 0 means that concept is not applied. Active slots compose in the
fixed order of ``CONCEPTS``. A generated task is kept only when its four
demonstrations are explained by exactly one valid concept vector, so every
active concept is visible and no composition masquerades as another.
"""
from __future__ import annotations

import argparse
import itertools
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .data import write_json

# Slot order is also the application order.
CONCEPTS = (
    ("rotate", ("none", "90", "180", "270")),
    ("reflect", ("none", "vertical", "horizontal", "main_diagonal", "anti_diagonal")),
    ("translate_direction", ("none", "left", "right", "up", "down")),
    ("translate_amount", ("none", "1", "2", "3")),
    ("recolor_source", ("none", "1", "2", "3", "4")),
    ("recolor_target", ("none", "5", "6", "7", "8")),
    ("recolor_nonzero", ("none", "2", "3", "4", "5")),
    ("mask", ("none", "border", "interior")),
    ("crop", ("none", "bounding_box")),
)
NAMES = tuple(name for name, _ in CONCEPTS)
INDEX = {name: i for i, name in enumerate(NAMES)}
OPERATIONS = ("rotate", "reflect", "translate", "recolor_exact", "recolor_nonzero",
              "mask", "crop")
HELD_TRANSLATIONS = {("right", "3"), ("left", "2"), ("up", "3"), ("down", "2")}
HELD_PAIRS = {frozenset(p) for p in (("rotate", "translate"),
                                     ("reflect", "recolor_nonzero"),
                                     ("translate", "mask"),
                                     ("recolor_exact", "crop"))}
CONSTRAINTS = (
    "translate_direction and translate_amount are both 0 or both nonzero",
    "recolor_source and recolor_target are both 0 or both nonzero",
    "rotate and reflect are not both nonzero (their compositions equal a single rotate/reflect)",
    "recolor_source and recolor_nonzero are not both nonzero (recolor_nonzero overrides)",
    "mask=border is not combined with crop (cropping a border-only grid is degenerate)",
)

SYMMETRY_OPTIONS = [(r, 0) for r in range(4)] + [(0, f) for f in range(1, 5)]
TRANSLATE_OPTIONS = [(0, 0)] + [(d, a) for d in range(1, 5) for a in range(1, 4)]
COLOR_OPTIONS = ([(0, 0, 0)] + [(s, t, 0) for s in range(1, 5) for t in range(1, 5)]
                 + [(0, 0, k) for k in range(1, 5)])
MASK_CROP_OPTIONS = [(m, c) for m in range(3) for c in range(2) if not (m == 1 and c)]


class EmptyCropError(ValueError):
    """Cropping a grid without any nonblack cell is undefined."""


def value(vec, name):
    return CONCEPTS[INDEX[name]][1][vec[INDEX[name]]]


def is_valid(vec):
    vec = tuple(vec)
    if len(vec) != len(CONCEPTS) or any(not 0 <= v < len(vals)
                                        for v, (_, vals) in zip(vec, CONCEPTS)):
        return False
    rot, refl, direction, amount, source, target, nonzero, mask, crop = vec
    return ((direction == 0) == (amount == 0) and (source == 0) == (target == 0)
            and not (rot and refl) and not (source and nonzero)
            and not (mask == 1 and crop))


def all_vectors():
    """Every valid vector, including the all-zero identity."""
    for (rot, refl), (d, a), (s, t, k), (m, c) in itertools.product(
            SYMMETRY_OPTIONS, TRANSLATE_OPTIONS, COLOR_OPTIONS, MASK_CROP_OPTIONS):
        yield (rot, refl, d, a, s, t, k, m, c)


def operations(vec):
    rot, refl, direction, _, source, _, nonzero, mask, crop = vec
    active = (rot, refl, direction, source, nonzero, mask, crop)
    return [op for op, on in zip(OPERATIONS, active) if on]


def held_parameter(vec):
    translate = (value(vec, "translate_direction"), value(vec, "translate_amount"))
    source = vec[INDEX["recolor_source"]]
    return translate in HELD_TRANSLATIONS or bool(source and vec[INDEX["recolor_target"]] == source)


def vector_from_attributes(attrs):
    """Map one ``prepare_large_synthetic`` rule to its concept vector."""
    vec = [0] * len(CONCEPTS)

    def put(name, meaning):
        vec[INDEX[name]] = CONCEPTS[INDEX[name]][1].index(meaning)

    op = attrs["operation"]
    if op == "rotate":
        put("rotate", attrs["angle"])
    elif op == "reflect":
        put("reflect", attrs["axis"])
    elif op == "translate":
        put("translate_direction", attrs["direction"]); put("translate_amount", attrs["amount"])
    elif op == "recolor_exact":
        put("recolor_source", attrs["source_color"]); put("recolor_target", attrs["target_color"])
    elif op == "recolor_nonzero":
        put("recolor_nonzero", attrs["target_color"])
    elif op == "mask":
        put("mask", attrs["selection"])
    elif op == "crop":
        put("crop", "bounding_box")
    else:
        raise ValueError(op)
    return tuple(vec)


def _geometric(x, rot, refl, direction, amount):
    if rot:
        x = np.rot90(x, -rot)
    if refl:
        x = (np.fliplr, np.flipud, np.transpose,
             lambda z: np.fliplr(np.flipud(z)).T)[refl - 1](x)
    if direction:
        n, y = amount, np.zeros_like(x)
        if direction == 1: y[:, :-n] = x[:, n:]
        if direction == 2: y[:, n:] = x[:, :-n]
        if direction == 3: y[:-n, :] = x[n:, :]
        if direction == 4: y[n:, :] = x[:-n, :]
        x = y
    return x


def _recolor(x, source, target, nonzero):
    if source:
        x = x.copy(); x[x == source] = target + 4
    if nonzero:
        x = np.where(x != 0, nonzero + 1, 0)
    return x


def _mask_crop(x, mask, crop):
    if mask:
        y = np.zeros_like(x)
        if mask == 1:
            y[0, :] = x[0, :]; y[-1, :] = x[-1, :]; y[:, 0] = x[:, 0]; y[:, -1] = x[:, -1]
        else:
            y[1:-1, 1:-1] = x[1:-1, 1:-1]
        x = y
    if crop:
        ys, xs = np.nonzero(x)
        if not len(ys):
            raise EmptyCropError("crop of an all-black grid")
        x = x[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return x


def apply_concepts(grid, vec):
    if not is_valid(vec):
        raise ValueError(f"invalid concept vector {vec}")
    rot, refl, direction, amount, source, target, nonzero, mask, crop = vec
    x = _geometric(np.asarray(grid, dtype=np.int64), rot, refl, direction, amount)
    return np.ascontiguousarray(_mask_crop(_recolor(x, source, target, nonzero), mask, crop))


def candidates(pairs):
    """All valid vectors consistent with every (input, output) pair.

    Recoloring maps black to black and nonblack to nonblack, so it commutes with
    mask and crop; the search checks the black/nonblack pattern first and only
    then tries the 21 color options.
    """
    xs = [np.asarray(x) for x, _ in pairs]
    ys = [np.asarray(y) for _, y in pairs]
    found = []
    for (rot, refl), (d, a) in itertools.product(SYMMETRY_OPTIONS, TRANSLATE_OPTIONS):
        geo = [_geometric(x, rot, refl, d, a) for x in xs]
        for m, c in MASK_CROP_OPTIONS:
            shaped = []
            for g, y in zip(geo, ys):
                try:
                    p = _mask_crop(g, m, c)
                except EmptyCropError:
                    break
                if p.shape != y.shape or not np.array_equal(p != 0, y != 0):
                    break
                shaped.append(p)
            else:
                for s, t, k in COLOR_OPTIONS:
                    if all(np.array_equal(_recolor(p, s, t, k), y) for p, y in zip(shaped, ys)):
                        found.append((rot, refl, d, a, s, t, k, m, c))
    return found


def step_phrases(vec):
    phrases = []
    for op in operations(vec):
        if op == "rotate":
            phrases.append(f"rotate the grid {value(vec, 'rotate')} degrees clockwise")
        elif op == "reflect":
            phrases.append(f"reflect the grid across the {value(vec, 'reflect').replace('_', ' ')} axis")
        elif op == "translate":
            n = value(vec, "translate_amount")
            phrases.append(f"shift every cell {n} {'cell' if n == '1' else 'cells'} "
                           f"{value(vec, 'translate_direction')}, filling gaps with black")
        elif op == "recolor_exact":
            phrases.append(f"replace color {value(vec, 'recolor_source')} with color "
                           f"{value(vec, 'recolor_target')}")
        elif op == "recolor_nonzero":
            phrases.append(f"recolor every nonblack cell as color {value(vec, 'recolor_nonzero')}")
        elif op == "mask":
            phrases.append("keep only the outer border and turn the interior black"
                           if value(vec, "mask") == "border" else
                           "keep only the interior and turn the outer border black")
        else:
            phrases.append("crop to the smallest rectangle containing every nonblack cell")
    return phrases


def descriptions(vec):
    steps = step_phrases(vec)
    first = ", then ".join(steps)
    return [first[0].upper() + first[1:] + ".", "Apply in order: " + "; ".join(steps) + "."]


def program(vec):
    fields = {"rotate": ("rotate",), "reflect": ("reflect",),
              "translate": ("translate_direction", "translate_amount"),
              "recolor_exact": ("recolor_source", "recolor_target"),
              "recolor_nonzero": ("recolor_nonzero",), "mask": ("mask",), "crop": ("crop",)}
    return [{"operation": op, **{f: value(vec, f) for f in fields[op]}} for op in operations(vec)]


def random_grid(vec, rng):
    h, w = rng.randint(8, 14), rng.randint(8, 14)
    palette = rng.sample(range(1, 10), 3)
    source = vec[INDEX["recolor_source"]]
    if source and source not in palette:
        palette[0] = source
    density = rng.uniform(.2, .4)
    grid = np.array([[rng.choice(palette) if rng.random() < density else 0
                      for _ in range(w)] for _ in range(h)], dtype=np.int64)
    if vec[INDEX["crop"]]:
        top, bottom, left, right = (rng.randint(0, 2) for _ in range(4))
        if top: grid[:top] = 0
        if bottom: grid[h - bottom:] = 0
        if left: grid[:, :left] = 0
        if right: grid[:, w - right:] = 0
    grid[h // 2, w // 2] = source or palette[0]
    return grid


def make_task(vec, rng, attempts=300):
    """Five pairs whose four demonstrations identify exactly ``vec``."""
    for _ in range(attempts):
        try:
            pairs = [(x, apply_concepts(x, vec))
                     for x in (random_grid(vec, rng) for _ in range(5))]
        except EmptyCropError:
            continue
        if candidates(pairs[:4]) == [tuple(vec)]:
            return [{"input": x.tolist(), "output": y.tolist()} for x, y in pairs]
    raise RuntimeError(f"no identifiable task for {vec} after {attempts} attempts")


def family_pairs(vec):
    return {frozenset(p) for p in itertools.combinations(operations(vec), 2)}


def vector_groups():
    """seen: 1–2 operations, no held parameter or pair; the rest are OOD groups."""
    groups = {"seen": [], "ood_param": [], "ood_pair": [], "ood_depth": []}
    for vec in all_vectors():
        k = len(operations(vec))
        if not 1 <= k <= 3:
            continue
        if held_parameter(vec):
            if k == 1:
                groups["ood_param"].append(vec)
        elif family_pairs(vec) & HELD_PAIRS:
            if k == 2:
                groups["ood_pair"].append(vec)
        elif k <= 2:
            groups["seen"].append(vec)
        else:
            groups["ood_depth"].append(vec)
    return groups


def generate(out, seed=0, single_train=16, single_eval=4, pair_train=3, pair_eval=1,
             ood_param_tasks=12, ood_tasks=3, depth_vectors=60):
    rng = random.Random(seed)
    groups = vector_groups()
    plan = []
    for vec in groups["seen"]:
        n_train, n_eval = ((single_train, single_eval) if len(operations(vec)) == 1
                           else (pair_train, pair_eval))
        plan += [(vec, "train")] * n_train + [(vec, "val")] * n_eval + [(vec, "test")] * n_eval
    plan += [(vec, "ood_param") for vec in groups["ood_param"] for _ in range(ood_param_tasks)]
    plan += [(vec, "ood_pair") for vec in groups["ood_pair"] for _ in range(ood_tasks)]
    depth = rng.sample(groups["ood_depth"], min(depth_vectors, len(groups["ood_depth"])))
    plan += [(vec, "ood_depth") for vec in depth for _ in range(ood_tasks)]

    visual, annotations = [], []
    for vec, split in plan:
        pairs = make_task(vec, rng)
        tid = f"C{rng.getrandbits(80):020x}"
        visual.append({"task_id": tid, "split": split, "train": pairs[:4], "test": pairs[4:]})
        annotations.append({
            "task_id": tid, "concept_vector": list(vec),
            "concepts": dict(zip(NAMES, vec)),
            "active_operations": operations(vec), "program": program(vec),
            "descriptions": descriptions(vec), "source": "concept_synthetic_exact_generator"})
    rng.shuffle(visual)

    counts = {s: sum(r["split"] == s for r in visual)
              for s in ("train", "val", "test", "ood_param", "ood_pair", "ood_depth")}
    by_depth = {s: dict(sorted(Counter(len(operations(v)) for v, sp in plan if sp == s).items()))
                for s in counts}
    out = Path(out)
    write_json(out / "visual.json", visual)
    write_json(out / "annotations.json", annotations)
    write_json(out / "provenance.json", {
        "seed": seed, "grid_height_width_range": [8, 14],
        "concepts": [{"slot": i, "name": name, "values": dict(enumerate(vals))}
                     for i, (name, vals) in enumerate(CONCEPTS)],
        "zero_means": "concept not applied",
        "application_order": list(NAMES), "constraints": list(CONSTRAINTS),
        "valid_vectors_including_identity": sum(1 for _ in all_vectors()),
        "identifiability": "the 4 demonstrations of every task are consistent with exactly one valid vector",
        "splits": {
            "train/val/test": "1-2 operations; no held parameter; no held operation pair; val/test are new instances of train vectors",
            "ood_param": "single operation with held direction×amount or source×target (as in synthetic_large_v1)",
            "ood_pair": "2 operations forming a held pair: " + ", ".join(
                sorted("+".join(sorted(p)) for p in HELD_PAIRS)),
            "ood_depth": f"3 operations, every pair seen in train; {len(depth)} of "
                         f"{len(groups['ood_depth'])} vectors sampled"},
        "vectors_per_group": {k: len(v) for k, v in groups.items()},
        "tasks_per_split": counts, "tasks_by_operation_count": by_depth,
        "human_descriptions": False})
    print({"tasks": len(visual), "splits": counts})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic_concepts_v1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--single-train", type=int, default=16)
    p.add_argument("--single-eval", type=int, default=4)
    p.add_argument("--pair-train", type=int, default=3)
    p.add_argument("--pair-eval", type=int, default=1)
    p.add_argument("--ood-param-tasks", type=int, default=12)
    p.add_argument("--ood-tasks", type=int, default=3)
    p.add_argument("--depth-vectors", type=int, default=60)
    a = p.parse_args()
    generate(a.out, a.seed, a.single_train, a.single_eval, a.pair_train, a.pair_eval,
             a.ood_param_tasks, a.ood_tasks, a.depth_vectors)

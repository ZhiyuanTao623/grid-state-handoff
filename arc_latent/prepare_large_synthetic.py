"""Generate a larger, parameter-compositional synthetic ARC benchmark."""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import write_json

FORMAL_FIELDS = ("operation", "angle", "axis", "direction", "amount",
                 "source_color", "target_color", "selection")


@dataclass(frozen=True)
class Rule:
    name: str
    attrs: dict
    ood: bool = False


def attrs(operation, **kwargs):
    out = {field: "none" for field in FORMAL_FIELDS}
    out.update(operation=operation, **{k: str(v) for k, v in kwargs.items()})
    return out


def rule_catalog():
    rules = []
    for angle in (90, 180, 270):
        rules.append(Rule(f"rotate_{angle}", attrs("rotate", angle=angle, selection="all_cells")))
    for axis in ("vertical", "horizontal", "main_diagonal", "anti_diagonal"):
        rules.append(Rule(f"reflect_{axis}", attrs("reflect", axis=axis, selection="all_cells")))
    held_shift = {("right", 3), ("left", 2), ("up", 3), ("down", 2)}
    for direction in ("left", "right", "up", "down"):
        for amount in (1, 2, 3):
            rules.append(Rule(f"translate_{direction}_{amount}",
                              attrs("translate", direction=direction, amount=amount,
                                    selection="all_cells"),
                              (direction, amount) in held_shift))
    for source in (1, 2, 3, 4):
        for target in (5, 6, 7, 8):
            rules.append(Rule(f"recolor_{source}_to_{target}",
                              attrs("recolor_exact", source_color=source,
                                    target_color=target, selection="source_color"),
                              target == source + 4))
    for target in (2, 3, 4, 5):
        rules.append(Rule(f"recolor_nonzero_to_{target}",
                          attrs("recolor_nonzero", target_color=target,
                                selection="nonzero")))
    rules.append(Rule("keep_border", attrs("mask", selection="border")))
    rules.append(Rule("keep_interior", attrs("mask", selection="interior")))
    rules.append(Rule("crop_nonzero_bbox", attrs("crop", selection="bounding_box")))
    return rules


def apply_rule(grid, rule: Rule):
    x = np.asarray(grid, dtype=np.int64)
    a = rule.attrs
    op = a["operation"]
    if op == "rotate":
        turns_clockwise = int(a["angle"]) // 90
        y = np.rot90(x, -turns_clockwise)
    elif op == "reflect":
        axis = a["axis"]
        y = {"vertical": np.fliplr, "horizontal": np.flipud,
             "main_diagonal": np.transpose,
             "anti_diagonal": lambda z: np.fliplr(np.flipud(z)).T}[axis](x)
    elif op == "translate":
        n = int(a["amount"])
        y = np.zeros_like(x)
        if a["direction"] == "right": y[:, n:] = x[:, :-n]
        if a["direction"] == "left": y[:, :-n] = x[:, n:]
        if a["direction"] == "down": y[n:, :] = x[:-n, :]
        if a["direction"] == "up": y[:-n, :] = x[n:, :]
    elif op == "recolor_exact":
        y = x.copy(); y[x == int(a["source_color"])] = int(a["target_color"])
    elif op == "recolor_nonzero":
        y = np.where(x != 0, int(a["target_color"]), 0)
    elif op == "mask":
        y = np.zeros_like(x)
        if a["selection"] == "border":
            y[0, :] = x[0, :]; y[-1, :] = x[-1, :]
            y[:, 0] = x[:, 0]; y[:, -1] = x[:, -1]
        else:
            y[1:-1, 1:-1] = x[1:-1, 1:-1]
    elif op == "crop":
        ys, xs = np.nonzero(x)
        y = x[ys.min():ys.max()+1, xs.min():xs.max()+1]
    else:
        raise ValueError(op)
    return y.tolist()


def descriptions(rule):
    a = rule.attrs
    op = a["operation"]
    if op == "rotate":
        return [f"Rotate the entire grid {a['angle']} degrees clockwise.",
                f"Turn the full image clockwise by {a['angle']} degrees."]
    if op == "reflect":
        return [f"Reflect the entire grid across the {a['axis'].replace('_', ' ')} axis.",
                f"Mirror all cells using the {a['axis'].replace('_', ' ')} axis."]
    if op == "translate":
        return [f"Shift all cells {a['amount']} positions {a['direction']}, filling with black without wrapping.",
                f"Move the image {a['direction']} by {a['amount']} cells; discard overflow and use black for gaps."]
    if op == "recolor_exact":
        return [f"Replace every color {a['source_color']} cell with color {a['target_color']}.",
                f"Recolor {a['source_color']} as {a['target_color']} and leave every other cell unchanged."]
    if op == "recolor_nonzero":
        return [f"Recolor every nonblack cell as color {a['target_color']}.",
                f"Replace all nonzero colors with {a['target_color']} while preserving black."]
    if op == "mask" and a["selection"] == "border":
        return ["Keep only the outer border cells and turn the interior black.",
                "Erase all cells except those on the grid boundary."]
    if op == "mask":
        return ["Keep only interior cells and turn the outer border black.",
                "Erase the grid boundary while preserving its interior."]
    return ["Crop the grid to the smallest rectangle containing every nonblack cell.",
            "Remove empty outer rows and columns around the nonzero pattern."]


def random_grid(rule, rng):
    h, w = rng.randint(8, 14), rng.randint(8, 14)
    palette = rng.sample(range(1, 10), 3)
    if rule.attrs["operation"] == "recolor_exact":
        source = int(rule.attrs["source_color"])
        if source not in palette:
            palette[0] = source
    grid = [[rng.choice(palette) if rng.random() < .32 else 0 for _ in range(w)] for _ in range(h)]
    if rule.attrs["operation"] == "crop":
        # Force a nonempty black margin so cropping is nontrivial and well-defined.
        grid[0] = [0] * w; grid[-1] = [0] * w
        for row in grid: row[0] = row[-1] = 0
        grid[h // 2][w // 2] = palette[0]
    if rule.attrs["operation"] == "recolor_exact":
        grid[h // 2][w // 2] = int(rule.attrs["source_color"])
    return grid


def generate(out, n=24, seed=0):
    rng = random.Random(seed)
    visual, annotations = [], []
    rules = rule_catalog()
    for rule_index, rule in enumerate(rules):
        for task_index in range(n):
            if rule.ood:
                split = "ood"
            else:
                split = "train" if task_index < int(.68*n) else (
                    "val" if task_index < int(.84*n) else "test")
            pairs = []
            for _ in range(5):
                x = random_grid(rule, rng)
                pairs.append({"input": x, "output": apply_rule(x, rule)})
            tid = f"L{rng.getrandbits(80):020x}"
            visual.append({"task_id": tid, "split": split,
                           "train": pairs[:4], "test": pairs[4:]})
            annotations.append({"task_id": tid, "concept_id": rule.name,
                                "descriptions": descriptions(rule),
                                "source": "large_synthetic_exact_generator",
                                "attributes": rule.attrs})
    rng.shuffle(visual)
    out = Path(out)
    write_json(out / "visual.json", visual)
    write_json(out / "annotations.json", annotations)
    write_json(out / "provenance.json", {
        "seed": seed, "tasks_per_rule_configuration": n,
        "grid_height_width_range": [8, 14], "rule_configurations": len(rules),
        "seen_rule_configurations": sum(not r.ood for r in rules),
        "ood_rule_configurations": sum(r.ood for r in rules),
        "ood_definition": "held direction×distance and source×target combinations; every individual value occurs in train",
        "formal_fields": list(FORMAL_FIELDS), "human_descriptions": False})
    print({"tasks": len(visual), "rules": len(rules),
           "splits": {s: sum(r["split"] == s for r in visual)
                      for s in ("train", "val", "test", "ood")}})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic_large_v1")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    generate(a.out, a.n, a.seed)

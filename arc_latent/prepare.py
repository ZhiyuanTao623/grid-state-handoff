"""Offline preparation; annotations and visual records are written separately."""
import argparse
import random
from pathlib import Path

from .data import read_json, write_json

TEXTS = [
    ["Reflect the whole grid across the vertical axis, swapping left and right.",
     "Reverse the order of columns in the entire grid."],
    ["Reflect the whole grid across the horizontal axis, swapping top and bottom.",
     "Reverse the order of rows in the entire grid."],
    ["Rotate the entire grid 90 degrees clockwise.", "Turn the whole grid a quarter turn clockwise."],
    ["Rotate the entire grid 180 degrees.", "Turn the whole grid a half turn."],
    ["Shift all cells one column to the right, fill with black, and discard cells past the edge.",
     "Move the grid contents right by one cell without wrapping; use black for empty cells."],
    ["Recolor every nonblack cell red and keep black cells unchanged.",
     "Replace every nonzero color with red, preserving positions and the black background."],
]
ATTRS = [
    ("reflection", "vertical", "unchanged"), ("reflection", "horizontal", "unchanged"),
    ("rotation90", "none", "unchanged"), ("rotation180", "none", "unchanged"),
    ("translation", "none", "unchanged"), ("recolor", "none", "recolor"),
]


def transform(x, op):
    if op == 0:
        return [row[::-1] for row in x]
    if op == 1:
        return [row[:] for row in x[::-1]]
    if op == 2:
        return [list(row) for row in zip(*x[::-1])]
    if op == 3:
        return [row[::-1] for row in x[::-1]]
    if op == 4:
        return [[0] + row[:-1] for row in x]
    if op == 5:
        return [[2 if c else 0 for c in row] for row in x]
    raise ValueError(op)


def synthetic(out, n=30, side=6, seed=0):
    rng = random.Random(seed)
    visual, annotations = [], []
    seen_inputs = set()
    for op in range(6):
        for color_index, color in enumerate([1, 3, 4, 5]):
            ood = color_index == op % 4
            for j in range(n):
                split = "ood" if ood else ("train" if j < int(.7*n) else "val" if j < int(.85*n) else "test")
                pairs = []
                for _ in range(5):
                    while True:
                        x = [[color if rng.random() < .35 else 0 for _ in range(side)] for _ in range(side)]
                        key = tuple(map(tuple, x))
                        if key not in seen_inputs and all(transform(x, i) != transform(x, op) for i in range(6) if i != op):
                            seen_inputs.add(key)
                            break
                    pairs.append({"input": x, "output": transform(x, op)})
                tid = f"s{rng.getrandbits(64):016x}"  # no rule/color encoded in ID
                visual.append({"task_id": tid, "split": split, "train": pairs[:4], "test": pairs[4:]})
                operation, axis, color_change = ATTRS[op]
                annotations.append({"task_id": tid, "concept_id": str(op), "descriptions": TEXTS[op],
                                    "source": "synthetic_template_not_human",
                                    "attributes": {"operation": operation, "axis": axis,
                                                   "selection": "all_cells", "color_change": color_change},
                                    "input_color": color})
    rng.shuffle(visual)
    write_json(Path(out)/"visual.json", visual)
    write_json(Path(out)/"annotations.json", annotations)
    write_json(Path(out)/"provenance.json", {"seed": seed, "kind": "synthetic_realizations",
               "held_out_combination": "color_index == operation_index % 4", "human_descriptions": False,
               "warning": "test IDs are new realizations of six known rules, not unseen ARC rule families"})


def larc(source, out, seed=0):
    visual, annotations = [], []
    audit = {"raw_tasks": 0, "no_successful_description": 0, "too_few_demos": 0}
    for path in sorted((Path(source)/"dataset/tasks_json").glob("*.json")):
        raw = read_json(path)
        audit["raw_tasks"] += 1
        tid = Path(raw["name"]).stem
        descriptions = raw["descriptions"]
        descriptions = descriptions.values() if isinstance(descriptions, dict) else descriptions
        accepted = []
        for d in descriptions:
            builds = d.get("builds", {})
            builds = builds.values() if isinstance(builds, dict) else builds
            if not any(b.get("success") is True for b in builds):
                continue
            text = " ".join(d.get(k, "").strip() for k in ["see_description", "grid_description", "do_description"]).strip()
            if text and text not in accepted:
                accepted.append(text)
        if not accepted:
            audit["no_successful_description"] += 1
            continue
        if len(raw["train"]) < 2:
            audit["too_few_demos"] += 1
            continue
        visual.append({"task_id": tid, "split": "", "train": raw["train"], "test": raw["test"]})
        annotations.append({"task_id": tid, "concept_id": tid, "descriptions": accepted,
                            "source": "LARC_human_builder_success", "attributes": {}})
    if not visual:
        raise ValueError("No eligible LARC records found; check source path/schema")
    random.Random(seed).shuffle(visual)
    for i, row in enumerate(visual):
        row["split"] = "train" if i < int(.7*len(visual)) else "val" if i < int(.85*len(visual)) else "test"
    audit.update(eligible_tasks=len(visual), descriptions=sum(len(a["descriptions"]) for a in annotations), seed=seed)
    for name, obj in [("visual", visual), ("annotations", annotations), ("audit", audit)]:
        write_json(Path(out)/f"{name}.json", obj)
    print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["synthetic", "larc"])
    p.add_argument("--out", required=True)
    p.add_argument("--source", default="external/LARC")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--side", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.kind == "synthetic":
        synthetic(a.out, a.n, a.side, a.seed)
    else:
        larc(a.source, a.out, a.seed)

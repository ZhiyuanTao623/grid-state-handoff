"""Evaluate five existing explicit-state checkpoints for auxiliary paper tables.

This script intentionally computes only B quantities.  The whole-task A
diagnostics use the three A checkpoints reported elsewhere in the paper.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from arc_latent import stepwise_executor as se
from arc_latent.data import read_json


@torch.no_grad()
def evaluate_last_oracle(executors, data, task_ids, device, batch=64):
    counts = {"tasks": 0, "last_oracle": 0}
    by_length = defaultdict(list)
    for task_id in task_ids:
        by_length[len(data[task_id]["steps"])].append(task_id)

    for length, group in by_length.items():
        for start in range(0, len(group), batch):
            chunk = group[start : start + batch]
            intermediate = [
                torch.stack([data[t]["query"][step] for t in chunk]).to(device)
                for step in range(length + 1)
            ]
            steps = [[data[t]["steps"][step] for t in chunk] for step in range(length)]
            last = se.apply_step(
                executors, intermediate[length - 1], steps[length - 1], "hard", device
            ).argmax(1)
            last_oracle = (last == intermediate[length]).flatten(1).all(1)
            counts["tasks"] += len(chunk)
            counts["last_oracle"] += int(last_oracle.sum())
    return counts


def main():
    se.set_schema("v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    annotations_path = Path("data/synthetic_concepts_v1/annotations.json")
    visual_path = Path("data/synthetic_concepts_v1/visual.json")
    annotations = {row["task_id"]: row for row in read_json(annotations_path)}
    rows = se.load_rows(visual_path, annotations)
    split_rows = defaultdict(list)
    for row in rows:
        split_rows[row["split"]].append(row)

    selected = {
        "test_two_step": [row for row in split_rows["test"] if len(se.decompose(annotations[row["task_id"]]["concept_vector"])) == 2],
        "ood_pair": split_rows["ood_pair"],
        "ood_depth": split_rows["ood_depth"],
    }
    data = se.build_steps([row for rows_ in selected.values() for row in rows_], annotations, 14)

    per_seed = {}
    for seed in range(5):
        stored = json.loads(
            (Path("runs/stepwise_executor") / f"stepwise_final_seed{seed}" / "results.json").read_text(encoding="utf-8")
        )
        executors = se.load_executors(
            Path("runs/stepwise_executor") / f"stepwise_final_seed{seed}" / "executor.pt", device
        )
        per_seed[str(seed)] = {}
        for split, rows_ in selected.items():
            counts = evaluate_last_oracle(executors, data, [row["task_id"] for row in rows_], device)
            if split == "test_two_step":
                stored_count = stored["test"]["hard"]["by_operation_count"]["2"]
                counts["full"] = stored_count["correct"]
            else:
                stored_count = stored[split]["hard"]
                counts["full"] = stored_count["correct"]
            if counts["tasks"] != stored_count["tasks"]:
                raise ValueError(f"Task-count mismatch for seed {seed}, split {split}")
            per_seed[str(seed)][split] = counts
        print(seed, per_seed[str(seed)], flush=True)

    aggregate = {}
    for split in selected:
        totals = {
            key: sum(per_seed[str(seed)][split][key] for seed in range(5))
            for key in ("tasks", "full", "last_oracle")
        }
        seed_full = [
            per_seed[str(seed)][split]["full"] / per_seed[str(seed)][split]["tasks"]
            for seed in range(5)
        ]
        seed_last = [
            per_seed[str(seed)][split]["last_oracle"] / per_seed[str(seed)][split]["tasks"]
            for seed in range(5)
        ]
        aggregate[split] = {
            **totals,
            "full_pooled": totals["full"] / totals["tasks"],
            "last_oracle_pooled": totals["last_oracle"] / totals["tasks"],
            "full_mean": float(np.mean(seed_full)),
            "full_sd": float(np.std(seed_full, ddof=1)),
            "last_oracle_mean": float(np.mean(seed_last)),
            "last_oracle_sd": float(np.std(seed_last, ddof=1)),
        }

    output = {"device": str(device), "per_seed": per_seed, "aggregate": aggregate}
    path = Path("runs/stepwise_executor/controls/b_aux_five_seeds.json")
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()

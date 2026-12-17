"""Build same-checkpoint data for the frozen-A composition-gap figure."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from arc_latent import stepwise_executor as se
from arc_latent.data import read_json


def checkpoint(seed):
    if seed == 0:
        return Path("runs/representation_controls/onehot_seed0/executor.pt")
    return Path(f"runs/concept_rule_token_512_l4_extra20k_seed{seed}/executor.pt")


def main():
    se.set_schema("v1")
    device = torch.device("cpu")
    annotations = {
        row["task_id"]: row
        for row in read_json("data/synthetic_concepts_v1/annotations.json")
    }
    rows = se.load_rows("data/synthetic_concepts_v1/visual.json", annotations)
    by_split = {
        split: [row for row in rows if row["split"] == split]
        for split in ("ood_pair", "ood_depth")
    }
    data = se.build_steps(
        [row for split_rows in by_split.values() for row in split_rows], annotations, 14
    )
    diagnostics = json.loads(
        Path("runs/stepwise_executor/controls/attribution_diagnose.json").read_text(
            encoding="utf-8"
        )
    )

    aggregate = {split: defaultdict(Counter) for split in by_split}
    per_seed = {}
    for seed in range(3):
        model = se.load_executors(checkpoint(seed), device)
        per_seed[str(seed)] = {}
        for split, split_rows in by_split.items():
            task_ids = [row["task_id"] for row in split_rows]
            rollout = se.predict(model, se.query_items(data, task_ids), device, "hard", batch=64)
            stored = diagnostics["records"][split][str(seed)]
            per_seed[str(seed)][split] = {}
            for task_id in task_ids:
                record = stored[task_id]
                signature = record["signature"]
                success = torch.equal(rollout[task_id], data[task_id]["query"][-1])
                per_seed[str(seed)][split][task_id] = success
                bucket = aggregate[split][signature]
                bucket["n"] += 1
                bucket["A_local_all"] += int(record["A_local_all"])
                bucket["A_full"] += int(record["A_full"])
                bucket["A_rollout"] += int(success)
        print(f"evaluated frozen A seed {seed}", flush=True)

    sets = {}
    for split, groups in aggregate.items():
        sets[split] = {"by_signature": {}}
        for signature, counts in sorted(groups.items()):
            n = counts["n"]
            sets[split]["by_signature"][signature] = {
                "n": n,
                "A_local_all": counts["A_local_all"] / n,
                "A_full": counts["A_full"] / n,
                "A_rollout": counts["A_rollout"] / n,
            }

    output = {"sets": sets, "per_seed_rollout": per_seed}
    path = Path("runs/stepwise_executor/controls/frozen_a_gap_figure.json")
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

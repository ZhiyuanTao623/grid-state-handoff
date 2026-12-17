"""Summarize the 2026-09-22 state-interface and depth controls."""
import json
from pathlib import Path

import numpy as np


SPLITS = ("test", "ood_param", "ood_pair", "ood_depth")


def read_rates(paths, mode):
    rows = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append([100 * data[split][mode]["task_exact"] for split in SPLITS])
    return np.asarray(rows)


def show(label, paths, mode):
    rates = read_rates(paths, mode)
    means = rates.mean(0)
    stds = rates.std(0, ddof=1) if len(rates) > 1 else np.zeros(len(SPLITS))
    cells = " | ".join(f"{mean:.1f} +/- {std:.1f}" for mean, std in zip(means, stds))
    print(f"{label:27s} | {cells} | n={len(rates)}")
    for seed, row in enumerate(rates):
        print(f"  seed {seed}: " + ", ".join(f"{split}={value:.1f}" for split, value in zip(SPLITS, row)))
    return rates


root = Path("runs/stepwise_executor")
groups = [
    ("latent", sorted(root.glob("segmented_latent_seed*/results.json")), "segmented"),
    ("latent + reset", sorted(root.glob("segmented_reset_seed*/results.json")), "segmented"),
    ("linear logit re-entry", sorted(root.glob("segmented_linear_reembed_seed*/results.json")), "segmented"),
    ("explicit soft", sorted(root.glob("stepwise_final_seed*/results.json")), "soft"),
    ("explicit hard", sorted(root.glob("stepwise_final_seed*/results.json")), "hard"),
    ("one-shot L4", [Path("runs/representation_controls/onehot_seed0/results.json")], "exact"),
    ("one-shot L8", sorted(Path("runs/stepwise_attribution/oneshot_L8").glob("onehot_seed*/results.json")), "exact"),
    ("one-shot L12", sorted(Path("runs/stepwise_attribution/oneshot_L12").glob("onehot_seed*/results.json")), "exact"),
]

print("method                      | " + " | ".join(SPLITS) + " | seeds")
results = {label: show(label, paths, mode) for label, paths, mode in groups}

print("\nPaired explicit-hard minus latent gaps (same five seeds):")
gap = results["explicit hard"] - results["latent"]
for split, values in zip(SPLITS, gap.T):
    print(f"{split}: {values.mean():.1f} +/- {values.std(ddof=1):.1f}; seeds "
          + ", ".join(f"{value:.1f}" for value in values))

print("\nThree-seed boundary ladder relative to plain latent seeds 0-2:")
base = results["latent"][:3]
for label in ("latent + reset", "linear logit re-entry"):
    delta = results[label] - base
    print(label + ": " + ", ".join(
        f"{split} {values.mean():+.1f} +/- {values.std(ddof=1):.1f}" for split, values in zip(SPLITS, delta.T)))

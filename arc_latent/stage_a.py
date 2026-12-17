"""Only visual.json is opened. Checkpoint selection uses visual validation loss."""
import argparse
import copy
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import canvas, episode_batch, load_visual, sha256, write_json
from .visual import VisualPatternModel


def grid_loss(logits, y):
    # Per-task foreground/background-balanced CE; padding gets only 10% weight.
    losses = F.cross_entropy(logits, y, reduction="none")
    weights = torch.where(y == 10, .1, torch.where(y == 0, 1., 2.))
    return ((losses*weights).flatten(1).sum(1)/weights.flatten(1).sum(1)).mean()


@torch.no_grad()
def evaluate(model, rows, device, batch=32):
    model.eval()
    total, cells, correct, exact, losses = 0, 0, 0, 0, 0.
    for start in range(0, len(rows), batch):
        part = rows[start:start+batch]
        # All test pairs count; task exact requires every query to be correct.
        for row in part:
            xs = torch.stack([canvas(p["input"], model.side) for p in row["train"]])[None].to(device)
            ys = torch.stack([canvas(p["output"], model.side) for p in row["train"]])[None].to(device)
            z = model.encode(xs, ys)
            task_ok = True
            for pair in row["test"]:
                x = canvas(pair["input"], model.side)[None].to(device)
                y = canvas(pair["output"], model.side)[None].to(device)
                logits = model.execute(x, z)
                pred = logits.argmax(1)
                mask = y != 10
                correct += ((pred == y) & mask).sum().item()
                cells += mask.sum().item()
                task_ok &= bool((pred == y).all())
                losses += grid_loss(logits, y).item()/len(row["test"])
            total += 1
            exact += task_ok
    return {"task_exact": exact/max(total, 1), "cell_accuracy": correct/max(cells, 1),
            "loss": losses/max(total, 1), "tasks": total}


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    rows = load_visual(a.visual)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("Nonempty disjoint train and validation tasks required")
    model = VisualPatternModel(a.side, a.dim, a.layers).to(device)
    initial = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    start_time = time.time()
    for step in range(1, a.steps+1):
        model.train()
        batch = rng.choices(train, k=a.batch)
        xs, ys, x, y = episode_batch(batch, a.side, a.support, rng, device)
        loss = grid_loss(model(xs, ys, x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % a.eval_every == 0 or step == a.steps:
            metrics = evaluate(model, val, device)
            record = dict(step=step, train_loss=loss.item(), val=metrics)
            history.append(record)
            print(record, flush=True)
            if metrics["loss"] < best:
                best = metrics["loss"]
                torch.save({"model": model.state_dict(), "config": model.config, "step": step,
                            "visual_sha256": sha256(a.visual), "seed": a.seed}, out/"visual.pt")
    ckpt = torch.load(out/"visual.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval().requires_grad_(False)
    result = {s: evaluate(model, [r for r in rows if r["split"] == s], device)
              for s in ["train", "val", "test", "ood"] if any(r["split"] == s for r in rows)}
    random_model = VisualPatternModel(**model.config).to(device)
    random_model.load_state_dict(initial)
    random_model.eval().requires_grad_(False)
    latents, random_latents = [], []
    with torch.no_grad():
        for r in rows:
            xs = torch.stack([canvas(p["input"], a.side) for p in r["train"]])[None].to(device)
            ys = torch.stack([canvas(p["output"], a.side) for p in r["train"]])[None].to(device)
            latents.append(model.encode(xs, ys).cpu()[0])
            random_latents.append(random_model.encode(xs, ys).cpu()[0])
    payload = {"ids": [r["task_id"] for r in rows], "splits": [r["split"] for r in rows],
               "z": torch.stack(latents).detach(), "random_encoder_z": torch.stack(random_latents).detach(),
               "visual_sha256": sha256(a.visual), "checkpoint_sha256": sha256(out/"visual.pt"),
               "source": "amortized_visual_only", "seed": a.seed}
    torch.save(payload, out/"embeddings.pt")
    write_json(out/"stage_a_metrics.json", {"metrics": result, "history": history,
               "elapsed_seconds": time.time()-start_time,
               "parameters": sum(p.numel() for p in model.parameters()),
               "args": vars(a), "checkpoint_sha256": payload["checkpoint_sha256"],
               "embeddings_sha256": sha256(out/"embeddings.pt")})
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--visual", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--side", type=int, default=6)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=2, help="Layers in each of E and F (4 total by default)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--support", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())

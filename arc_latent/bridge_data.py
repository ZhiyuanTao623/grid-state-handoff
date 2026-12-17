"""Stage B reads frozen embeddings and annotations, never visual models or grids."""
import torch

from .data import read_json, sha256


def load_bridge(embedding_path, annotation_path, control="trained", seed=0):
    payload = torch.load(embedding_path, map_location="cpu", weights_only=True)
    z = payload["z"].detach().float().clone()
    if z.requires_grad or not torch.isfinite(z).all():
        raise ValueError("Invalid frozen embedding artifact")
    ids = payload["ids"]
    if len(set(ids)) != len(ids) or len(ids) != len(z):
        raise ValueError("Invalid embedding IDs")
    annotations = read_json(annotation_path)
    lookup = {a["task_id"]: a for a in annotations}
    if len(lookup) != len(annotations):
        raise ValueError("Duplicate annotation IDs")
    ann = [lookup[tid] for tid in ids]
    splits = payload["splits"]
    masks = {s: torch.tensor([x == s for x in splits]) for s in set(splits)}
    if not masks.get("train", torch.tensor(False)).any() or not masks.get("val", torch.tensor(False)).any():
        raise ValueError("Training and validation task splits required")
    gen = torch.Generator().manual_seed(seed)
    if control == "random_encoder":
        z = payload["random_encoder_z"].float().clone()
    elif control == "gaussian":
        z = torch.randn(z.shape, generator=gen)
    elif control == "mean":
        z = z[masks["train"]].mean(0, keepdim=True).expand_as(z).clone()
    elif control == "shuffle_train":
        ix = masks["train"].nonzero().flatten()
        z[ix] = z[ix[torch.randperm(len(ix), generator=gen)]]
    elif control != "trained":
        raise ValueError(control)
    # Fit preprocessing only on Stage B train tasks.
    mean = z[masks["train"]].mean(0)
    std = z[masks["train"]].std(0).clamp_min(.01)
    z = (z-mean)/std
    meta = {"embedding_sha256": sha256(embedding_path), "annotation_sha256": sha256(annotation_path),
            "control": control, "seed": seed, "mean": mean, "std": std,
            "visual_checkpoint_sha256": payload.get("checkpoint_sha256")}
    return z, ann, masks, ids, meta


def retrieval_metrics(scores, positives):
    if not positives.any(1).all():
        raise ValueError("Every query must have a positive in the declared candidate gallery")
    ranked = positives.gather(1, scores.argsort(1, descending=True))
    ranks = ranked.float().argmax(1)+1
    return {"R@1": (ranks <= 1).float().mean().item(),
            "R@5": (ranks <= 5).float().mean().item(),
            "MRR": (1/ranks.float()).mean().item(), "queries": len(scores),
            "candidates": scores.shape[1]}

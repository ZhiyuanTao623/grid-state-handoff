"""ClipCap-style soft prefix. The LM is frozen but its forward retains autograd."""
import argparse
import copy
import random
from pathlib import Path

import torch
from torch import nn

from .bridge_data import load_bridge
from .data import sha256, write_json

PROMPT = "The transformation rule is:"


class PrefixMapper(nn.Module):
    def __init__(self, dim, lm_dim, tokens=8, hidden=128, kind="mlp"):
        super().__init__()
        self.tokens, self.lm_dim, self.kind = tokens, lm_dim, kind
        if kind in {"linear", "mlp"}:
            self.net = nn.Linear(dim, tokens*lm_dim) if kind == "linear" else nn.Sequential(
                nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, tokens*lm_dim))
        else:
            # A small query Transformer over four learned views of the same z.
            # This is a capacity ablation, not a faithful BLIP-2 Q-Former.
            self.memory = nn.Linear(dim, 4*hidden)
            self.queries = nn.Parameter(torch.randn(1, tokens, hidden)*.02)
            self.transformer = nn.TransformerDecoder(nn.TransformerDecoderLayer(
                hidden, 4, hidden*4, dropout=0., batch_first=True), 2)
            self.output = nn.Linear(hidden, lm_dim)
            self.hidden = hidden

    def forward(self, z):
        if self.kind in {"linear", "mlp"}:
            return self.net(z).reshape(-1, self.tokens, self.lm_dim)
        mem = self.memory(z).reshape(-1, 4, self.hidden)
        return self.output(self.transformer(self.queries.expand(len(z), -1, -1), mem))


def lm_batch(lm, mapper, tokenizer, z, texts, max_length=96):
    device = z.device
    prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=False)
    targets = [tokenizer.encode(" "+t, add_special_tokens=False)[:max_length-1] + [tokenizer.eos_token_id] for t in texts]
    full = [prompt_ids + t for t in targets]
    length = max(map(len, full))
    ids = torch.full((len(z), length), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, seq in enumerate(full):
        ids[i, :len(seq)] = torch.tensor(seq, device=device)
        mask[i, :len(seq)] = 1
        labels[i, len(prompt_ids):len(seq)] = ids[i, len(prompt_ids):len(seq)]
    prefix = mapper(z)
    embeds = torch.cat([prefix, lm.get_input_embeddings()(ids)], 1)
    mask = torch.cat([torch.ones(len(z), mapper.tokens, dtype=mask.dtype, device=device), mask], 1)
    labels = torch.cat([torch.full((len(z), mapper.tokens), -100, dtype=torch.long, device=device), labels], 1)
    # DO NOT wrap in no_grad: gradients must flow through frozen LM to soft prefix.
    return lm(inputs_embeds=embeds, attention_mask=mask, labels=labels, use_cache=False).loss


@torch.no_grad()
def decode(lm, mapper, tokenizer, z, max_tokens=64):
    prompt = torch.tensor(tokenizer.encode(PROMPT, add_special_tokens=False), device=z.device)[None]
    inputs = torch.cat([mapper(z[None]), lm.get_input_embeddings()(prompt)], 1)
    output = lm(inputs_embeds=inputs, use_cache=True)
    cache = output.past_key_values
    tokens = []
    for _ in range(max_tokens):
        token = output.logits[:, -1].argmax(-1)
        if token.item() == tokenizer.eos_token_id:
            break
        tokens.append(token.item())
        output = lm(input_ids=token[:, None], past_key_values=cache, use_cache=True)
        cache = output.past_key_values
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def main(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    z, ann, masks, ids, meta = load_bridge(a.embeddings, a.annotations, a.control, a.seed)
    z = z.to(a.device)
    tokenizer = AutoTokenizer.from_pretrained(a.lm)
    tokenizer.pad_token = tokenizer.eos_token
    lm = AutoModelForCausalLM.from_pretrained(a.lm).to(a.device)
    lm.eval().requires_grad_(False)
    mapper = PrefixMapper(z.shape[1], lm.config.n_embd, a.tokens, a.hidden, a.bridge).to(a.device)
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=a.lr)
    train = masks["train"].nonzero().flatten().tolist()
    val = masks["val"].nonzero().flatten().tolist()
    history, best, saved = [], float("inf"), None
    for step in range(1, a.steps+1):
        mapper.train()
        ix = rng.choices(train, k=a.batch)
        texts = [rng.choice(ann[i]["descriptions"]) if a.multiple else ann[i]["descriptions"][0] for i in ix]
        loss = lm_batch(lm, mapper, tokenizer, z[ix], texts, a.max_length)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mapper.parameters())
        assert all(p.grad is None for p in lm.parameters())
        torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
        optimizer.step()
        if step % a.eval_every == 0 or step == a.steps:
            mapper.eval()
            vals = []
            with torch.no_grad():
                for start in range(0, len(val), a.batch):
                    v = val[start:start+a.batch]
                    vals.append((len(v), lm_batch(lm, mapper, tokenizer, z[v], [ann[i]["descriptions"][0] for i in v], a.max_length).item()))
            score = sum(n*x for n, x in vals)/sum(n for n, _ in vals)
            history.append({"step": step, "train_loss": loss.item(), "val_loss": score})
            print(history[-1], flush=True)
            if score < best:
                best, saved = score, copy.deepcopy(mapper.state_dict())
    mapper.load_state_dict(saved)
    mapper.eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for s in ["test", "ood"]:
        indices = masks.get(s, torch.zeros(len(z), dtype=torch.bool)).nonzero().flatten().tolist()
        if a.limit:
            indices = indices[:a.limit]  # explicitly labelled smoke subset
        for i in indices:
            predictions.append({"task_id": ids[i], "split": s, "text": decode(lm, mapper, tokenizer, z[i], a.max_length)})
    assert sha256(a.embeddings) == meta["embedding_sha256"]
    torch.save({"mapper": mapper.cpu().state_dict(), "meta": meta, "args": vars(a)}, out/"prefix.pt")
    write_json(out/"predictions.json", predictions)
    write_json(out/"prefix_metrics.json", {"history": history, "args": vars(a),
               "trainable_parameters": sum(p.numel() for p in mapper.parameters()),
               "frozen_lm_parameters": sum(p.numel() for p in lm.parameters()),
               "lm_resolved_revision": getattr(lm.config, "_commit_hash", None),
               "embedding_sha256": meta["embedding_sha256"], "predictions": len(predictions)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lm", default="distilbert/distilgpt2")
    p.add_argument("--bridge", choices=["linear", "mlp", "query"], default="mlp")
    p.add_argument("--control", choices=["trained", "random_encoder", "gaussian", "mean", "shuffle_train"], default="trained")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--max-length", type=int, default=96)
    p.add_argument("--limit", type=int, default=0, help="0 evaluates all held-out tasks")
    p.add_argument("--multiple", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())

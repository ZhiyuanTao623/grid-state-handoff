"""Stepwise execution study: execute every primitive of a concept vector in turn.

v1 rules are compositions x -> x1 -> ... -> y of primitives applied in a fixed order. With the same
executor architecture, concept encoder (per-slot one-hot) and update budget as the single-shot
executor, variants differ only in how the rule is executed:

- ``stepwise_final`` (B): one shared executor applied once per primitive token, chained through
  softmax-weighted colour embeddings; loss on the final output only.
- ``stepwise_separate``: as B, but each primitive family (rotate, reflect, ...) has its own executor.
- ``stepwise_supervised`` (C): the shared executor is trained on every primitive transition with gold
  intermediate grids (teacher forcing); inference chains argmax predictions.
- ``single_plus_primitives`` (D): the single-shot executor trained on full tasks plus the same primitive
  transitions as extra examples; separates the stepwise structure from the extra supervision.
- ``segmented_latent_aux``: the latent-handoff executor with an auxiliary intermediate-grid readout;
  the supervised readout is never fed into the next segment or used at inference.
- A (single-shot) is read from ``runs/representation_controls/onehot_seed0``.

Intermediate grids come from the synthetic program. Only train/val tasks are used for training and
selection; evaluation-task intermediates are used for diagnostics only.
Subcommands: train, opus, report, order, frontends, diagnose, report_controls.
"""
import argparse
import copy
import itertools
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .concept_rule_token import SPLITS, load_rows, summarize
from .concept_schemas import V1Schema, get_schema
from .data import canvas, read_json, sha256, write_json
from .own_rule_token import RuleTokenExecutor
from .stage_a import grid_loss

VARIANTS = ('stepwise_final', 'stepwise_supervised', 'single_plus_primitives', 'stepwise_separate',
            'recurrent_whole', 'sequence_oneshot', 'single_shot', 'scratchpad_latent',
            'segmented_latent', 'segmented_latent_aux', 'segmented_reset', 'segmented_linear_reembed',
            'segmented_linear_norm', 'segmented_sigmoid_l1', 'segmented_softmax_t2',
            'segmented_untied_codebook', 'segmented_untied_codebook64', 'segmented_dist_match',
            'segmented_untied_codebook_init', 'segmented_adapter', 'segmented_cond_adapter',
            'segmented_latent_ss')
MODES = {'stepwise_final': ('soft', 'hard'), 'stepwise_supervised': ('hard',),
         'single_plus_primitives': ('single',), 'stepwise_separate': ('soft', 'hard'),
         'recurrent_whole': ('soft', 'hard'), 'sequence_oneshot': ('sequence',), 'single_shot': ('single',),
         'scratchpad_latent': ('soft', 'hard'), 'segmented_latent': ('segmented',),
         'segmented_latent_aux': ('segmented',),
         'segmented_reset': ('segmented',), 'segmented_linear_reembed': ('segmented',),
         'segmented_linear_norm': ('segmented',), 'segmented_sigmoid_l1': ('segmented',),
         'segmented_softmax_t2': ('segmented',),
         'segmented_untied_codebook': ('segmented',),
         'segmented_untied_codebook64': ('segmented',),
         'segmented_dist_match': ('segmented',),
         'segmented_untied_codebook_init': ('segmented',),
         'segmented_adapter': ('segmented',), 'segmented_cond_adapter': ('segmented',),
         'segmented_latent_ss': ('segmented',)}
OP_SLOTS = V1Schema.op_slots
EVAL_SPLITS = ('val', 'test', 'ood_param', 'ood_pair', 'ood_depth')
NUM_CLASSES = 11

# The concept schema (v1 composable grid concepts by default); ``set_schema`` switches every helper below.
SCHEMA = V1Schema()
FAMILIES = SCHEMA.families


def set_schema(name):
    global SCHEMA, FAMILIES
    SCHEMA = get_schema(name)
    FAMILIES = SCHEMA.families


# ---------------------------------------------------------------- primitives

def operations(vec):
    return SCHEMA.operations(vec)


def apply_concepts(grid, step):
    return SCHEMA.apply_step(grid, step)


def onehot_slots(vectors):
    return SCHEMA.onehot(vectors)


def check_train_coverage(fed, ids, train_ids):
    """Every slot value the executor reads at evaluation must also be read in training.

    ``fed``: tid -> concept vectors given to the executor (whole vector and/or primitive steps)."""
    values = lambda tids: [{int(v[s]) for t in tids for v in fed[t]} for s in range(len(SCHEMA.slot_sizes))]
    seen, used = values(train_ids), values(ids)
    missing = {s: sorted(used[s] - seen[s]) for s in range(len(seen)) if used[s] - seen[s]}
    if missing:
        raise ValueError(f'Concept values (slot: values) absent from train: {missing}')


def decompose(vec):
    """Primitive vectors in execution order (v1: ``prepare_concept_synthetic.OPERATIONS``; v2: object step, transform)."""
    return SCHEMA.decompose(vec)


def program_in_order(grid, steps):
    """Apply single-operation vectors in the given (possibly non-canonical) order."""
    x = np.asarray(grid)
    for step in steps:
        x = apply_concepts(x, step)
    return x


def intermediate_grids(grid, vec):
    grids, x = [], np.asarray(grid)
    for step in decompose(vec):
        x = apply_concepts(x, step)
        grids.append(x)
    return grids


def family_index(step):
    return SCHEMA.family_index(step)


def build_steps(rows, annotations, side):
    data = {}
    for r in rows:
        tid = r['task_id']
        vec = tuple(annotations[tid]['concept_vector'])

        def chain(pair):
            grids = [pair['input']] + [g.tolist() for g in intermediate_grids(pair['input'], vec)]
            if grids[-1] != pair['output']:
                raise ValueError(f'stepwise program disagrees with the stored output for {tid}')
            return torch.stack([canvas(g, side) for g in grids])

        data[tid] = {'vector': vec, 'steps': decompose(vec), 'demos': torch.stack([chain(p) for p in r['train']]),
                     'query': chain(r['test'][0])}
    return data


# ---------------------------------------------------------------- execution

def execute_soft(model, probs, token):
    """``RuleTokenExecutor.execute`` with a colour distribution per cell instead of hard colours."""
    pixels = torch.einsum('bchw,cd->bhwd', probs, model.color.weight).flatten(1, 2) + model.position()
    states = model.decoder(torch.cat([token[:, None], pixels], 1))[:, 1:]
    return model.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, model.side, model.side)


def step_token(model, steps, index, device):
    """Token for one chain position; a scratchpad executor adds the identity of the step it is running."""
    token = model.rule_token(onehot_slots(steps).to(device))
    if index is not None and getattr(model, 'SCRATCHPAD', False):
        token = token + model.step_embed[index]
    return token


def apply_step(executors, inputs, steps, mode, device, index=None):
    """One primitive per sample. With several executors each sample is routed by its primitive family.

    ``inputs`` are hard grids (mode 'hard') or colour distributions (mode 'soft')."""
    groups = [family_index(s) for s in steps] if len(executors) > 1 else [0] * len(steps)
    if len(set(groups)) == 1:
        model = executors[groups[0]]
        token = step_token(model, steps, index, device)
        return execute_soft(model, inputs, token) if mode == 'soft' else model.execute(inputs, token)
    out = None
    for g in sorted(set(groups)):
        members = [i for i, v in enumerate(groups) if v == g]
        idx = torch.tensor(members, device=inputs.device)
        model = executors[g]
        token = step_token(model, [steps[i] for i in members], index, device)
        logits = execute_soft(model, inputs[idx], token) if mode == 'soft' else model.execute(inputs[idx], token)
        if out is None:
            out = logits.new_empty((len(steps),) + tuple(logits.shape[1:]))
        out[idx] = logits
    return out


def run_chain(executors, x, step_lists, mode, device):
    """Execute every sample's step list (all of equal length); returns the final logits."""
    probs = F.one_hot(x, NUM_CLASSES).permute(0, 3, 1, 2).float() if mode == 'soft' else None
    logits = None
    for k in range(len(step_lists[0])):
        steps = [sl[k] for sl in step_lists]
        if mode == 'soft':
            logits = apply_step(executors, probs, steps, 'soft', device, k)
            probs = logits.softmax(1)
        else:
            logits = apply_step(executors, x, steps, 'hard', device, k)
            x = logits.argmax(1)
    return logits


class SequenceTokenExecutor(RuleTokenExecutor):
    """Executor that reads the whole ordered primitive-token sequence and executes once (no intermediate grids)."""

    MAX_STEPS = 5

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.step_embed = nn.Parameter(torch.randn(self.MAX_STEPS, dim) * .02)

    def execute_sequence(self, x, tokens):
        """tokens: (batch, K, dim) primitive tokens in execution order."""
        k = tokens.shape[1]
        pixels = self.color(x).flatten(1, 2) + self.position()
        states = self.decoder(torch.cat([tokens + self.step_embed[:k], pixels], 1))[:, k:]
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class ScratchpadExecutor(RuleTokenExecutor):
    """Generic visual scratchpad: K visual steps with a learned step identity but no primitive alignment.

    Every step reads the whole concept token plus an embedding of the step index, so the model produces the
    same number of intermediate grids as the stepwise executor without being told what each step should do.
    """

    SCRATCHPAD = True
    MAX_STEPS = 5

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.step_embed = nn.Parameter(torch.randn(self.MAX_STEPS, dim) * .02)


class SegmentedLatentExecutor(RuleTokenExecutor):
    """Primitive-aligned recurrent depth without decoded intermediate grids.

    The same Transformer block is applied once per supplied primitive. Pixel hidden states pass
    directly between segments; only the final segment is decoded. This matches the parameter count,
    primitive order, and number of Transformer applications of aligned rollout while removing its
    explicit grid-state interface.
    """

    def execute_segmented(self, x, tokens):
        """tokens: (batch, K, dim) primitive tokens in execution order."""
        logits, _ = self.execute_segmented_with_intermediates(x, tokens)
        return logits

    def execute_segmented_with_intermediates(self, x, tokens):
        """Return final logits and pre-boundary logits without feeding either back.

        The auxiliary-training control supervises these intermediate readouts, but the next segment
        still receives the original latent states.  Its inference interface is therefore identical
        to ``segmented_latent``.
        """
        states = self.color(x).flatten(1, 2) + self.position()
        intermediate = []
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            logits = self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)
            if k + 1 < tokens.shape[1]:
                intermediate.append(logits)
        return logits, intermediate

    def execute_segmented_scheduled(self, x, tokens, references, prob):
        """Training-time scheduled sampling: at each non-final boundary, each sample's hidden state is
        replaced with probability ``prob`` by the input encoding of its reference intermediate grid.
        With ``prob=0`` this is exactly ``execute_segmented``."""
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1] and prob > 0:
                forced = self.color(references[k]).flatten(1, 2) + self.position()
                use = torch.rand(states.shape[0], 1, 1, device=states.device) < prob
                states = torch.where(use, forced, states)
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedResetExecutor(RuleTokenExecutor):
    """Latent segments with an input-style reset at every primitive boundary.

    Hidden pixel states remain continuous, but each non-final boundary re-adds the learned spatial
    positions and applies a learned LayerNorm. This tests whether boundary normalization and spatial
    anchoring, without decoding a grid, account for the benefit of explicit state feedback.
    """

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.boundary_norm = nn.LayerNorm(dim)

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                states = self.boundary_norm(states + self.position())
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedLinearReembedExecutor(RuleTokenExecutor):
    """Latent segments projected through grid logits and linearly re-embedded at each boundary.

    Unlike explicit soft feedback, this interface uses neither a softmax nor an argmax. It isolates
    the low-dimensional colour-logit projection plus return to the canonical colour/position input
    stream from categorical normalization or discretization.
    """

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                logits = self.head(states)
                states = torch.einsum('bnc,cd->bnd', logits, self.color.weight) + self.position()
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedLinearNormExecutor(RuleTokenExecutor):
    """Unnormalized logit re-entry stabilized by LayerNorm after every non-final boundary."""

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.boundary_norm = nn.LayerNorm(dim)

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                logits = self.head(states)
                reembedded = torch.einsum('bnc,cd->bnd', logits, self.color.weight) + self.position()
                states = self.boundary_norm(reembedded)
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedSigmoidL1Executor(RuleTokenExecutor):
    """Non-softmax convex re-entry: sigmoid color weights normalized to the probability simplex."""

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                weights = self.head(states).sigmoid()
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
                states = torch.einsum('bnc,cd->bnd', weights, self.color.weight) + self.position()
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedSoftmaxT2Executor(RuleTokenExecutor):
    """Convex color-state re-entry using a fixed softmax temperature of two."""

    TEMPERATURE = 2.

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                weights = (self.head(states) / self.TEMPERATURE).softmax(-1)
                states = torch.einsum('bnc,cd->bnd', weights, self.color.weight) + self.position()
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedUntiedCodebookExecutor(RuleTokenExecutor):
    """Quantized latent handoff over a codebook that is not the shared colour dictionary.

    Spatial indexing and convex normalization are identical to grid-state re-entry; the only
    change is that boundary weights index a freely learned codebook instead of the colour
    embeddings consumed at the visual input interface.
    """

    CODES = NUM_CLASSES

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dim = self.config['dim']
        self.boundary_head = nn.Linear(dim, self.CODES)
        self.codebook = nn.Parameter(torch.randn(self.CODES, dim) * dim ** -.5)

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                weights = self.boundary_head(states).softmax(-1)
                states = torch.einsum('bnc,cd->bnd', weights, self.codebook) + self.position()
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedUntiedCodebook64Executor(SegmentedUntiedCodebookExecutor):
    """Same untied boundary codebook with 64 entries, testing codebook capacity."""

    CODES = 64


class SegmentedUntiedCodebookInitExecutor(SegmentedUntiedCodebookExecutor):
    """Untied 11-entry codebook initialized as a copy of the shared interface, then trained separately.

    At initialization the boundary head equals the output head and the codebook equals the input colour
    embedding, so the network computes exactly grid-state re-entry; only the persistent tying is removed.
    Shared modules consume the RNG first, so they match the grid-state executor of the same seed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.no_grad():
            self.boundary_head.load_state_dict(self.head.state_dict())
            self.codebook.copy_(self.color.weight)


class SegmentedAdapterExecutor(RuleTokenExecutor):
    """Latent handoff through a learned residual adapter trained only by the final-grid loss.

    Each non-final boundary applies a pre-LayerNorm residual MLP, a LayerNorm, and re-adds the learned
    spatial positions, giving the hidden state a learned route back to an input-like, position-anchored
    scale without any colour dictionary, simplex, or auxiliary objective."""

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.adapter_norm = nn.LayerNorm(dim)
        self.adapter = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.boundary_norm = nn.LayerNorm(dim)

    def boundary(self, states, next_token):
        return self.boundary_norm(states + self.adapter(self.adapter_norm(states))) + self.position()

    def execute_segmented(self, x, tokens):
        states = self.color(x).flatten(1, 2) + self.position()
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                states = self.boundary(states, tokens[:, k + 1])
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side)


class SegmentedCondAdapterExecutor(SegmentedAdapterExecutor):
    """As ``SegmentedAdapterExecutor``, but the adapter also reads the next primitive's token, giving a
    primitive-specific projection of the hidden state into the next segment."""

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.adapter = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def boundary(self, states, next_token):
        cond = next_token[:, None].expand(-1, states.shape[1], -1)
        update = self.adapter(torch.cat([self.adapter_norm(states), cond], -1))
        return self.boundary_norm(states + update) + self.position()


class SegmentedDistMatchExecutor(RuleTokenExecutor):
    """Latent segments pushed, via a distribution-matching penalty, toward the marginal statistics of
    real input-grid embeddings -- without ever projecting onto the colour simplex.

    ``boundary_transform`` is a free (unconstrained) position-wise MLP with strictly more capacity than
    the LayerNorm-only structural controls (``SegmentedReset``, ``SegmentedLinearNorm``), so the
    distribution-matching hypothesis gets its best possible shot. Nothing in the architecture forces the
    boundary state into the colour dictionary's span or a probability simplex; only the training loss
    (an MMD penalty against sampled ``mathcal I(x)`` embeddings, added in ``segmented_dist_match_loss``)
    encourages the boundary distribution to resemble normal input embeddings. This isolates whether
    *distributional* resemblance to ordinary visual input is sufficient for composition, independent of
    literal decodability into a grid.
    """

    def __init__(self, side=14, formal_dim=38, dim=512, layers=4):
        super().__init__(side, formal_dim, dim, layers)
        self.boundary_transform = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def execute_segmented(self, x, tokens):
        logits, _ = self.execute_segmented_with_boundary(x, tokens)
        return logits

    def execute_segmented_with_boundary(self, x, tokens):
        """Return final logits and the post-transform boundary states fed into each later segment."""
        states = self.color(x).flatten(1, 2) + self.position()
        boundary_states = []
        for k in range(tokens.shape[1]):
            states = self.decoder(torch.cat([tokens[:, k:k + 1], states], 1))[:, 1:]
            if k + 1 < tokens.shape[1]:
                states = self.boundary_transform(states)
                boundary_states.append(states)
        return self.head(states).transpose(1, 2).reshape(-1, NUM_CLASSES, self.side, self.side), boundary_states


EXECUTOR_CLASSES = {'RuleTokenExecutor': RuleTokenExecutor, 'SequenceTokenExecutor': SequenceTokenExecutor,
                    'ScratchpadExecutor': ScratchpadExecutor,
                    'SegmentedLatentExecutor': SegmentedLatentExecutor,
                    'SegmentedResetExecutor': SegmentedResetExecutor,
                    'SegmentedLinearReembedExecutor': SegmentedLinearReembedExecutor,
                    'SegmentedLinearNormExecutor': SegmentedLinearNormExecutor,
                    'SegmentedSigmoidL1Executor': SegmentedSigmoidL1Executor,
                    'SegmentedSoftmaxT2Executor': SegmentedSoftmaxT2Executor,
                    'SegmentedUntiedCodebookExecutor': SegmentedUntiedCodebookExecutor,
                    'SegmentedUntiedCodebook64Executor': SegmentedUntiedCodebook64Executor,
                    'SegmentedDistMatchExecutor': SegmentedDistMatchExecutor,
                    'SegmentedUntiedCodebookInitExecutor': SegmentedUntiedCodebookInitExecutor,
                    'SegmentedAdapterExecutor': SegmentedAdapterExecutor,
                    'SegmentedCondAdapterExecutor': SegmentedCondAdapterExecutor}


def sequence_logits(model, x, step_lists, device):
    tokens = torch.stack([model.rule_token(onehot_slots([sl[k] for sl in step_lists]).to(device))
                          for k in range(len(step_lists[0]))], 1)
    return model.execute_sequence(x, tokens)


def segmented_logits(model, x, step_lists, device):
    tokens = torch.stack([model.rule_token(onehot_slots([sl[k] for sl in step_lists]).to(device))
                          for k in range(len(step_lists[0]))], 1)
    return model.execute_segmented(x, tokens)


def as_recurrent_whole(data):
    """Replace every primitive step by the whole concept vector, keeping the number of iterations."""
    for item in data.values():
        item['steps'] = [item['vector']] * len(item['steps'])
    return data


def load_executors(path, device):
    """Executors from a stepwise checkpoint ('models') or a single-executor checkpoint ('model')."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    states = checkpoint['models'] if 'models' in checkpoint else [checkpoint['model']]
    executor_class = EXECUTOR_CLASSES[checkpoint.get('executor_class', 'RuleTokenExecutor')]
    executors = nn.ModuleList()
    for state in states:
        model = executor_class(**checkpoint['config']).to(device)
        model.load_state_dict(state)
        executors.append(model)
    return executors.eval().requires_grad_(False)


# ---------------------------------------------------------------- losses

def transition_loss(model, data, chunk, rng, device):
    picks = [rng.randrange(4) for _ in chunk]
    x = torch.stack([data[t]['demos'][j][k] for (t, k), j in zip(chunk, picks)]).to(device)
    y = torch.stack([data[t]['demos'][j][k + 1] for (t, k), j in zip(chunk, picks)]).to(device)
    f = onehot_slots([data[t]['steps'][k] for t, k in chunk]).to(device)
    return grid_loss(model(x, f), y)


def single_loss(model, data, chunk, rng, device):
    picks = [rng.randrange(4) for _ in chunk]
    x = torch.stack([data[t]['demos'][j][0] for t, j in zip(chunk, picks)]).to(device)
    y = torch.stack([data[t]['demos'][j][-1] for t, j in zip(chunk, picks)]).to(device)
    f = onehot_slots([data[t]['vector'] for t in chunk]).to(device)
    return grid_loss(model(x, f), y)


def soft_chain_loss(executors, data, chunk, rng, device):
    groups = defaultdict(list)
    for t in chunk:
        groups[len(data[t]['steps'])].append((t, rng.randrange(4)))
    total = 0.
    for k, items in groups.items():
        x = torch.stack([data[t]['demos'][j][0] for t, j in items]).to(device)
        y = torch.stack([data[t]['demos'][j][k] for t, j in items]).to(device)
        logits = run_chain(executors, x, [data[t]['steps'] for t, _ in items], 'soft', device)
        total = total + grid_loss(logits, y) * len(items)
    return total / len(chunk)


def sequence_loss(model, data, chunk, rng, device):
    groups = defaultdict(list)
    for t in chunk:
        groups[len(data[t]['steps'])].append((t, rng.randrange(4)))
    total = 0.
    for k, items in groups.items():
        x = torch.stack([data[t]['demos'][j][0] for t, j in items]).to(device)
        y = torch.stack([data[t]['demos'][j][k] for t, j in items]).to(device)
        total = total + grid_loss(sequence_logits(model, x, [data[t]['steps'] for t, _ in items], device), y) * len(items)
    return total / len(chunk)


def segmented_loss(model, data, chunk, rng, device):
    groups = defaultdict(list)
    for t in chunk:
        groups[len(data[t]['steps'])].append((t, rng.randrange(4)))
    total = 0.
    for k, items in groups.items():
        x = torch.stack([data[t]['demos'][j][0] for t, j in items]).to(device)
        y = torch.stack([data[t]['demos'][j][k] for t, j in items]).to(device)
        logits = segmented_logits(model, x, [data[t]['steps'] for t, _ in items], device)
        total = total + grid_loss(logits, y) * len(items)
    return total / len(chunk)


def segmented_aux_loss(model, data, chunk, rng, device, intermediate_weight=1.):
    """Final-grid loss plus intermediate reconstruction, with latent inference unchanged."""
    groups = defaultdict(list)
    for t in chunk:
        groups[len(data[t]['steps'])].append((t, rng.randrange(4)))
    total = 0.
    for k, items in groups.items():
        x = torch.stack([data[t]['demos'][j][0] for t, j in items]).to(device)
        tokens = torch.stack([model.rule_token(onehot_slots([data[t]['steps'][step]
                                                             for t, _ in items]).to(device))
                              for step in range(k)], 1)
        final_logits, intermediate_logits = model.execute_segmented_with_intermediates(x, tokens)
        final_target = torch.stack([data[t]['demos'][j][k] for t, j in items]).to(device)
        loss = grid_loss(final_logits, final_target)
        if intermediate_logits:
            auxiliary = 0.
            for step, logits in enumerate(intermediate_logits, start=1):
                target = torch.stack([data[t]['demos'][j][step] for t, j in items]).to(device)
                auxiliary = auxiliary + grid_loss(logits, target)
            loss = loss + intermediate_weight * auxiliary / len(intermediate_logits)
        total = total + loss * len(items)
    return total / len(chunk)


def segmented_scheduled_loss(model, data, chunk, rng, device, prob):
    """Final-grid loss of latent handoff trained with scheduled sampling toward reference grid encodings."""
    groups = defaultdict(list)
    for t in chunk:
        groups[len(data[t]['steps'])].append((t, rng.randrange(4)))
    total = 0.
    for k, items in groups.items():
        x = torch.stack([data[t]['demos'][j][0] for t, j in items]).to(device)
        y = torch.stack([data[t]['demos'][j][k] for t, j in items]).to(device)
        tokens = torch.stack([model.rule_token(onehot_slots([data[t]['steps'][step]
                                                             for t, _ in items]).to(device))
                              for step in range(k)], 1)
        references = [torch.stack([data[t]['demos'][j][step] for t, j in items]).to(device)
                      for step in range(1, k)]
        logits = model.execute_segmented_scheduled(x, tokens, references, prob)
        total = total + grid_loss(logits, y) * len(items)
    return total / len(chunk)


def rbf_mmd2(x, y, scale_factors=(0.25, 0.5, 1., 2., 4.)):
    """Multi-scale RBF MMD^2 between two samples of vectors, bandwidth set by the median heuristic.

    Standard unbiased-in-spirit two-sample statistic (Gretton et al., 2012); the bandwidth is detached
    so gradients flow only through the kernel evaluations, not through the heuristic itself."""
    with torch.no_grad():
        med = torch.cdist(x, y).pow(2).median().clamp_min(1e-6)
    scales = [med * s for s in scale_factors]

    def kernel(a, b):
        d2 = torch.cdist(a, b).pow(2)
        return sum(torch.exp(-d2 / (2 * s)) for s in scales)

    return kernel(x, x).mean() + kernel(y, y).mean() - 2 * kernel(x, y).mean()


def sample_input_embeddings(model, data, train_ids, n_tasks, rng, device):
    """A fresh sample of real input-grid embeddings ``mathcal I(x)``, used only as a population reference
    for distribution matching -- never as a per-example intermediate target."""
    picks = rng.choices(train_ids, k=n_tasks)
    idx = [rng.randrange(4) for _ in picks]
    x = torch.stack([data[t]['demos'][j][0] for t, j in zip(picks, idx)]).to(device)
    return model.color(x).flatten(1, 2) + model.position()


def segmented_dist_match_loss(model, data, train_ids, chunk, rng, device, lam, ref_tasks, samples):
    """Final-grid loss plus an MMD penalty pushing boundary states toward real input-embedding statistics.

    The reference population is drawn fresh each step from ordinary task inputs (never the current
    example's true intermediate grid), so the penalty carries no per-example supervisory signal --
    only the population-level shape of ``mathcal I(x)``."""
    groups = defaultdict(list)
    for t in chunk:
        groups[len(data[t]['steps'])].append((t, rng.randrange(4)))
    total = 0.
    for k, items in groups.items():
        x = torch.stack([data[t]['demos'][j][0] for t, j in items]).to(device)
        y = torch.stack([data[t]['demos'][j][k] for t, j in items]).to(device)
        tokens = torch.stack([model.rule_token(onehot_slots([data[t]['steps'][step]
                                                             for t, _ in items]).to(device))
                              for step in range(k)], 1)
        logits, boundary_states = model.execute_segmented_with_boundary(x, tokens)
        loss = grid_loss(logits, y)
        for bstate in boundary_states:
            ref = sample_input_embeddings(model, data, train_ids, ref_tasks, rng, device).flatten(0, 1)
            b_flat = bstate.flatten(0, 1)
            n = min(samples, ref.shape[0], b_flat.shape[0])
            b_sample = b_flat[torch.randint(0, b_flat.shape[0], (n,), device=device)]
            ref_sample = ref[torch.randint(0, ref.shape[0], (n,), device=device)]
            loss = loss + lam * rbf_mmd2(b_sample, ref_sample)
        total = total + loss * len(items)
    return total / len(chunk)


@torch.no_grad()
def dist_match_diagnostic(model, data, ids, device, samples=4000):
    """Post-hoc check that distribution matching actually succeeded: MMD^2 between the trained boundary
    states and real input-grid embeddings on held-out two-primitive tasks, against a null floor computed
    from two disjoint draws of the real embedding population itself."""
    two_step = [t for t in ids if len(data[t]['steps']) == 2]
    if not two_step:
        return None
    x = torch.stack([data[t]['query'][0] for t in two_step]).to(device)
    tokens = torch.stack([model.rule_token(onehot_slots([data[t]['steps'][step] for t in two_step]).to(device))
                          for step in range(2)], 1)
    _, boundary = model.execute_segmented_with_boundary(x, tokens)
    if not boundary:
        return None
    b = boundary[0].flatten(0, 1)
    ref = (model.color(x).flatten(1, 2) + model.position()).flatten(0, 1)
    n = min(samples, b.shape[0], ref.shape[0])
    bi = torch.randperm(b.shape[0], device=device)[:n]
    ri = torch.randperm(ref.shape[0], device=device)[:n]
    ri2 = torch.randperm(ref.shape[0], device=device)[:n]
    return {'observed_mmd2': rbf_mmd2(b[bi], ref[ri]).item(),
            'reference_floor_mmd2': rbf_mmd2(ref[ri], ref[ri2]).item(), 'n': n}


def training_loss(variant, executors, data, train_ids, transitions, batch, rng, device,
                  intermediate_weight=1., dist_match_lambda=5., dist_match_ref_tasks=64, dist_match_samples=512,
                  scheduled_prob=0.):
    if variant == 'segmented_latent_ss':
        return segmented_scheduled_loss(executors[0], data, rng.choices(train_ids, k=batch), rng, device,
                                        scheduled_prob)
    if variant == 'segmented_dist_match':
        return segmented_dist_match_loss(executors[0], data, train_ids, rng.choices(train_ids, k=batch), rng, device,
                                         dist_match_lambda, dist_match_ref_tasks, dist_match_samples)
    if variant == 'single_shot':
        return single_loss(executors[0], data, rng.choices(train_ids, k=batch), rng, device)
    if variant == 'sequence_oneshot':
        return sequence_loss(executors[0], data, rng.choices(train_ids, k=batch), rng, device)
    if variant == 'segmented_latent_aux':
        return segmented_aux_loss(executors[0], data, rng.choices(train_ids, k=batch), rng, device,
                                  intermediate_weight)
    if variant in ('segmented_latent', 'segmented_reset', 'segmented_linear_reembed',
                   'segmented_linear_norm', 'segmented_sigmoid_l1', 'segmented_softmax_t2',
                   'segmented_untied_codebook', 'segmented_untied_codebook64',
                   'segmented_untied_codebook_init', 'segmented_adapter', 'segmented_cond_adapter'):
        return segmented_loss(executors[0], data, rng.choices(train_ids, k=batch), rng, device)
    if variant == 'stepwise_supervised':
        return transition_loss(executors[0], data, rng.choices(transitions, k=batch), rng, device)
    if variant == 'single_plus_primitives':
        half = batch // 2
        return (single_loss(executors[0], data, rng.choices(train_ids, k=half), rng, device) * half
                + transition_loss(executors[0], data, rng.choices(transitions, k=batch - half), rng, device)
                * (batch - half)) / batch
    return soft_chain_loss(executors, data, rng.choices(train_ids, k=batch), rng, device)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(executors, items, device, mode, batch=256):
    """items: tid -> {'x': input canvas, 'vector', 'steps', 'gold': final canvas, optional 'inter': [x0..xK]}.

    Returns per-task final correctness plus teacher-forced step accuracy and the first failing step
    of hard chaining (when gold intermediates are available)."""
    correct = {}
    step_ok = defaultdict(lambda: [0, 0])
    first_error = Counter()
    groups = defaultdict(list)
    for t, item in items.items():
        groups[len(item['steps'])].append(t)
    for k, tids in groups.items():
        for i in range(0, len(tids), batch):
            chunk = tids[i:i + batch]
            x = torch.stack([items[t]['x'] for t in chunk]).to(device)
            gold = torch.stack([items[t]['gold'] for t in chunk]).to(device)
            step_lists = [items[t]['steps'] for t in chunk]
            has_inter = all('inter' in items[t] for t in chunk)
            if k == 0:
                ok = (x == gold).flatten(1).all(1)
            elif mode == 'single':
                model = executors[0]
                token = model.rule_token(onehot_slots([items[t]['vector'] for t in chunk]).to(device))
                ok = (model.execute(x, token).argmax(1) == gold).flatten(1).all(1)
            elif mode == 'sequence':
                ok = (sequence_logits(executors[0], x, step_lists, device).argmax(1) == gold).flatten(1).all(1)
            elif mode == 'segmented':
                ok = (segmented_logits(executors[0], x, step_lists, device).argmax(1) == gold).flatten(1).all(1)
            else:
                if mode == 'soft':
                    ok = (run_chain(executors, x, step_lists, 'soft', device).argmax(1) == gold).flatten(1).all(1)
                else:
                    cur, first = x, torch.full((len(chunk),), -1, device=device)
                    for s in range(k):
                        cur = apply_step(executors, cur, [sl[s] for sl in step_lists], 'hard', device, s).argmax(1)
                        if has_inter:
                            target = torch.stack([items[t]['inter'][s + 1] for t in chunk]).to(device)
                            wrong = ~(cur == target).flatten(1).all(1)
                            first = torch.where((first < 0) & wrong, torch.full_like(first, s + 1), first)
                    ok = (cur == gold).flatten(1).all(1)
                    if has_inter:
                        first_error.update(f'{k}步中第{int(f)}步' if f > 0 else f'{k}步全对' for f in first.tolist())
                if has_inter:
                    for s in range(k):
                        src = torch.stack([items[t]['inter'][s] for t in chunk]).to(device)
                        tgt = torch.stack([items[t]['inter'][s + 1] for t in chunk]).to(device)
                        pred = apply_step(executors, src, [sl[s] for sl in step_lists], 'hard', device, s).argmax(1)
                        hit = (pred == tgt).flatten(1).all(1)
                        step_ok[f'{k}步中第{s + 1}步'][0] += int(hit.sum())
                        step_ok[f'{k}步中第{s + 1}步'][1] += len(chunk)
            correct.update(zip(chunk, ok.tolist()))
    return correct, {k: {'correct': c, 'tasks': n} for k, (c, n) in sorted(step_ok.items())}, dict(sorted(first_error.items()))


@torch.no_grad()
def predict(executors, items, device, mode, batch=256):
    """Final predicted canvases (CPU) per item."""
    preds = {}
    groups = defaultdict(list)
    for t, item in items.items():
        groups[len(item['steps'])].append(t)
    for k, tids in groups.items():
        for i in range(0, len(tids), batch):
            chunk = tids[i:i + batch]
            x = torch.stack([items[t]['x'] for t in chunk]).to(device)
            if k == 0:
                pred = x
            elif mode == 'single':
                token = executors[0].rule_token(onehot_slots([items[t]['vector'] for t in chunk]).to(device))
                pred = executors[0].execute(x, token).argmax(1)
            elif mode == 'sequence':
                pred = sequence_logits(executors[0], x, [items[t]['steps'] for t in chunk], device).argmax(1)
            elif mode == 'segmented':
                pred = segmented_logits(executors[0], x, [items[t]['steps'] for t in chunk], device).argmax(1)
            else:
                pred = run_chain(executors, x, [items[t]['steps'] for t in chunk], mode, device).argmax(1)
            preds.update(zip(chunk, pred.cpu()))
    return preds


@torch.no_grad()
def validation_loss(variant, executors, data, val_ids, device, batch=256):
    mode = MODES[variant][0]
    groups = defaultdict(list)
    for t in val_ids:
        groups[len(data[t]['steps'])].append(t)
    total = 0.
    for k, tids in groups.items():
        for i in range(0, len(tids), batch):
            chunk = tids[i:i + batch]
            x = torch.stack([data[t]['query'][0] for t in chunk]).to(device)
            y = torch.stack([data[t]['query'][-1] for t in chunk]).to(device)
            if mode == 'single':
                model = executors[0]
                logits = model.execute(x, model.rule_token(onehot_slots([data[t]['vector'] for t in chunk]).to(device)))
            elif mode == 'sequence':
                logits = sequence_logits(executors[0], x, [data[t]['steps'] for t in chunk], device)
            elif mode == 'segmented':
                logits = segmented_logits(executors[0], x, [data[t]['steps'] for t in chunk], device)
            else:
                logits = run_chain(executors, x, [data[t]['steps'] for t in chunk], mode, device)
            total += grid_loss(logits, y).item() * len(chunk)
    return total / len(val_ids)


def query_items(data, ids):
    return {t: {'x': data[t]['query'][0], 'vector': data[t]['vector'], 'steps': data[t]['steps'],
                'gold': data[t]['query'][-1], 'inter': data[t]['query']} for t in ids}


def load_split_data(a):
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = load_rows(a.visual, annotations)
    ids = [r['task_id'] for r in rows]
    split_of = {r['task_id']: r['split'] for r in rows}
    parts = {s: [t for t in ids if split_of[t] == s] for s in SPLITS}
    return annotations, rows, ids, parts


def limited(ids, a):
    return ids[:a.max_tasks_per_split] if a.max_tasks_per_split else ids


# ---------------------------------------------------------------- train / opus / report

def run_train(a):
    started = time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_root) / f'{a.variant}_seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    inputs = [a.visual, a.annotations]
    hashes = {p: sha256(p) for p in inputs}
    annotations, rows, ids, parts = load_split_data(a)
    data = build_steps(rows, annotations, a.side)
    check_train_coverage({t: ([data[t]['vector']] if a.variant in ('single_shot', 'single_plus_primitives',
                                                                   'recurrent_whole', 'scratchpad_latent') else [])
                          + ([] if a.variant in ('single_shot', 'recurrent_whole', 'scratchpad_latent')
                             else data[t]['steps'])
                          for t in ids}, ids, parts['train'])
    transitions = [(t, k) for t in parts['train'] for k in range(len(data[t]['steps']))]
    family_transitions = Counter(FAMILIES[family_index(data[t]['steps'][k])] for t, k in transitions)
    if a.variant in ('recurrent_whole', 'scratchpad_latent'):
        as_recurrent_whole(data)

    count = len(FAMILIES) if a.variant == 'stepwise_separate' else 1
    executor_class = {'sequence_oneshot': SequenceTokenExecutor,
                      'scratchpad_latent': ScratchpadExecutor,
                      'segmented_latent': SegmentedLatentExecutor,
                      'segmented_latent_aux': SegmentedLatentExecutor,
                      'segmented_latent_ss': SegmentedLatentExecutor,
                      'segmented_reset': SegmentedResetExecutor,
                      'segmented_linear_reembed': SegmentedLinearReembedExecutor,
                      'segmented_linear_norm': SegmentedLinearNormExecutor,
                      'segmented_sigmoid_l1': SegmentedSigmoidL1Executor,
                      'segmented_softmax_t2': SegmentedSoftmaxT2Executor,
                      'segmented_untied_codebook': SegmentedUntiedCodebookExecutor,
                      'segmented_untied_codebook64': SegmentedUntiedCodebook64Executor,
                      'segmented_dist_match': SegmentedDistMatchExecutor,
                      'segmented_untied_codebook_init': SegmentedUntiedCodebookInitExecutor,
                      'segmented_adapter': SegmentedAdapterExecutor,
                      'segmented_cond_adapter': SegmentedCondAdapterExecutor}.get(a.variant, RuleTokenExecutor)
    executors = nn.ModuleList([executor_class(a.side, SCHEMA.formal_dim, a.dim, a.layers)
                               for _ in range(count)]).to(device)
    opt = torch.optim.AdamW(executors.parameters(), lr=a.lr, weight_decay=.01)
    best, history = None, []
    for step in range(1, a.steps + 1):
        executors.train()
        scheduled_prob = max(0., 1. - step / (a.ss_decay_fraction * a.steps))
        loss = training_loss(a.variant, executors, data, parts['train'], transitions, a.batch, rng, device,
                             a.intermediate_weight, a.dist_match_lambda, a.dist_match_ref_tasks,
                             a.dist_match_samples, scheduled_prob)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(executors.parameters(), 1.)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            executors.eval()
            val_loss = validation_loss(a.variant, executors, data, parts['val'], device)
            history.append({'step': step, 'train_loss': loss.item(), 'val_loss': val_loss})
            print(a.variant, history[-1], flush=True)
            if best is None or val_loss < best[0]:
                best = (val_loss, step, copy.deepcopy(executors.state_dict()))
    executors.load_state_dict(best[2])
    executors.eval().requires_grad_(False)

    results = {}
    for split in EVAL_SPLITS:
        sid = limited(parts[split], a)
        results[split] = {}
        items = query_items(data, sid)
        if a.variant in ('recurrent_whole', 'scratchpad_latent'):
            # Primitive intermediates do not correspond to whole-token iterations; skip step diagnostics.
            for item in items.values():
                item.pop('inter')
        for mode in MODES[a.variant]:
            correct, step_ok, first_error = evaluate(executors, items, device, mode)
            entry = summarize([correct[t] for t in sid], sid, annotations)
            entry.update(teacher_forced_step_accuracy=step_ok, first_error_step=first_error)
            results[split][mode] = entry
        print(split, {m: round(results[split][m]['task_exact'], 3) for m in results[split]}, flush=True)

    torch.save({'models': [m.state_dict() for m in executors], 'config': executors[0].config,
                'executor_class': executor_class.__name__, 'best_step': best[1], 'variant': a.variant},
               out / 'executor.pt')
    write_json(out / 'results.json', results)
    diagnostic = (dist_match_diagnostic(executors[0], data, parts['val'], device)
                  if a.variant == 'segmented_dist_match' else None)
    if diagnostic is not None:
        print('dist_match_diagnostic', diagnostic, flush=True)
    write_json(out / 'protocol.json', {
        'args': vars(a), 'hashes': hashes, 'variant': a.variant, 'best_step': best[1], 'best_val_loss': best[0],
        'schema': SCHEMA.name,
        'history': history, 'train_transitions': len(transitions), 'train_tasks': len(parts['train']),
        'train_transitions_per_family': dict(family_transitions), 'executors': count,
        'parameters': sum(p.numel() for p in executors.parameters()), 'samples_per_update': a.batch,
        'selection': 'validation query loss of the final step under the variant inference mode',
        'privileged_training_signal': a.variant in ('stepwise_supervised', 'single_plus_primitives',
                                                     'segmented_latent_aux', 'segmented_latent_ss'),
        'scheduled_sampling': ({'reference': 'input encoding of the reference intermediate grid',
                                'prob_start': 1., 'prob_end': 0., 'decay_updates': a.ss_decay_fraction * a.steps,
                                'inference_and_selection': 'pure latent handoff'}
                               if a.variant == 'segmented_latent_ss' else None),
        'executor_class': executor_class.__name__,
        'dist_match_diagnostic': diagnostic,
        'executor_forwards_per_task': ('one shared latent segment per primitive' if a.variant in (
                                           'segmented_latent', 'segmented_latent_aux', 'segmented_reset',
                                           'segmented_linear_reembed',
                                           'segmented_linear_norm', 'segmented_sigmoid_l1',
                                           'segmented_softmax_t2', 'segmented_untied_codebook',
                                           'segmented_untied_codebook64', 'segmented_dist_match',
                                           'segmented_untied_codebook_init', 'segmented_adapter',
                                           'segmented_cond_adapter')
                                       else 'one shared latent segment per primitive' if a.variant == 'segmented_latent_ss'
                                       else 'one per primitive' if a.variant in (
                                           'stepwise_final', 'stepwise_separate', 'recurrent_whole',
                                           'scratchpad_latent') else 'one'),
        'intermediate_state': ({
            'segmented_latent': 'latent pixel states; no grid decoding or re-encoding',
            'segmented_latent_aux': ('latent pixel states; intermediate grid readout is supervised '
                                     'during training but is never fed back'),
            'segmented_reset': 'latent pixel states; learned LayerNorm and positions at boundaries',
            'segmented_linear_reembed': 'linear grid-logit projection and colour/position re-embedding; no softmax',
            'segmented_linear_norm': 'linear logit re-embedding followed by boundary LayerNorm',
            'segmented_sigmoid_l1': 'sigmoid-L1 normalized convex colour-state re-embedding',
            'segmented_softmax_t2': 'softmax-temperature-2 convex colour-state re-embedding',
            'segmented_untied_codebook': ('softmax convex re-embedding over an untied 11-entry learned '
                                         'codebook; not the shared colour dictionary'),
            'segmented_untied_codebook64': ('softmax convex re-embedding over an untied 64-entry learned '
                                           'codebook; not the shared colour dictionary'),
            'segmented_dist_match': ('free (unconstrained) boundary MLP regularized by an MMD penalty toward '
                                     'real input-embedding statistics; never projected onto the colour simplex'),
            'segmented_untied_codebook_init': ('softmax convex re-embedding over an untied 11-entry codebook '
                                              'initialized as a copy of the shared colour dictionary and head'),
            'segmented_adapter': ('latent pixel states through a learned residual MLP adapter, LayerNorm and '
                                  'restored positions; final-grid loss only'),
            'segmented_cond_adapter': ('as segmented_adapter, with the adapter also reading the next '
                                       'primitive token'),
            'segmented_latent_ss': ('latent pixel states at inference; during training each boundary state is '
                                    'replaced by the reference grid encoding with a probability decayed to 0'),
        }.get(a.variant, 'unchanged'))})
    write_json(out / 'audit.json', {'input_hashes_unchanged': hashes == {p: sha256(p) for p in inputs},
                                    'query_outputs_used_for_training': False, 'wall_seconds': time.time() - started})
    assert hashes == {p: sha256(p) for p in inputs}
    print('Completed', a.variant, 'in', round(time.time() - started, 1), 'seconds')


def run_opus(a):
    """Execute the concept vectors Claude Opus 5 wrote (saved describe answers) with each trained executor."""
    device = torch.device(a.device)
    annotations = {r['task_id']: r for r in read_json(a.annotations)}
    rows = {r['task_id']: r for r in load_rows(a.visual, annotations)}
    records = [json.loads(l) for l in Path(a.opus_calls).read_text(encoding='utf-8').splitlines() if l.strip()]
    records = {r['task_id']: r for r in records if r['protocol'] == 'describe'}
    tids = sorted(records)
    items = {}
    for t in tids:
        parsed = records[t]['parsed']
        if parsed is None:
            continue
        query = rows[t]['test'][0]
        items[t] = {'x': canvas(query['input'], a.side), 'vector': tuple(parsed), 'steps': decompose(parsed),
                    'gold': canvas(query['output'], a.side)}
    results = {'tasks': len(tids), 'parsed': len(items)}
    for variant in VARIANTS:
        path = Path(a.out_root) / f'{variant}_seed{a.seed}' / 'executor.pt'
        if not path.exists():
            continue
        executors = load_executors(path, device)
        for mode in MODES[variant]:
            correct, _, _ = evaluate(executors, items, device, mode)
            flags = [bool(correct.get(t, False)) for t in tids]
            results[f'{variant}:{mode}'] = {split: summarize([f for f, t in zip(flags, tids) if rows[t]['split'] == split],
                                                             [t for t in tids if rows[t]['split'] == split], annotations)
                                            for split in ('test', 'ood_param', 'ood_pair', 'ood_depth')}
            results[f'{variant}:{mode}']['all'] = summarize(flags, tids, annotations)
    write_json(Path(a.out_root) / f'opus_seed{a.seed}' / 'results.json', results)
    print(json.dumps({k: v['all']['task_exact'] for k, v in results.items() if isinstance(v, dict)}, indent=1))


LABELS = {('single_shot', 'single'): 'A 单步执行（现状）',
          ('stepwise_final', 'soft'): 'B 逐步共享执行器，只监督最终输出（软串联）',
          ('stepwise_final', 'hard'): 'B 同上，推理时硬串联',
          ('stepwise_supervised', 'hard'): 'C 逐步 + 中间监督（硬串联）',
          ('single_plus_primitives', 'single'): 'D 单步 + 中间转移当额外数据',
          ('stepwise_separate', 'soft'): '逐步，每类 primitive 独立执行器（软串联）',
          ('stepwise_separate', 'hard'): '逐步，每类 primitive 独立执行器（硬串联）'}


def run_report(a):
    root = Path(a.out_root)
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    pct = lambda e: f"{e['task_exact']:.1%}" if e else '—'
    loaded = {}
    a_path = Path(a.single_shot_run) / 'results.json'
    if a_path.exists():
        loaded[('single_shot', 'single')] = {sp: r['exact'] for sp, r in read_json(a_path).items()}
    for variant in VARIANTS[:3]:
        path = root / f'{variant}_seed{a.seed}' / 'results.json'
        if path.exists():
            r = read_json(path)
            for mode in MODES[variant]:
                loaded[(variant, mode)] = {sp: r[sp][mode] for sp in r}
    lines = ['# Stepwise execution：让执行器按 concept 逐步执行每个 primitive', '',
             f'v1 可组合 concept 数据，精确 concept 输入，seed {a.seed}（单 seed）。所有变体共用执行器结构（4 层、512 维 token）、'
             '逐槽 one-hot concept 编码器、1.5 万次更新（每次 64 个样本）和验证集损失选择；只改变执行方式。'
             '中间网格来自合成程序，训练与选择只用 train/val；评价题的中间网格只用于诊断。', '',
             '## 整题正确率', '', '| 变体 | ' + ' | '.join(splits) + ' |', '|---|' + '---:|' * len(splits)]
    for key, label in LABELS.items():
        if key in loaded:
            lines.append(f'| {label} | ' + ' | '.join(pct(loaded[key].get(sp)) for sp in splits) + ' |')

    lines += ['', '## 按操作个数（精确 concept）', '', '| 变体 | 划分 | 1 个操作 | 2 个操作 | 3 个操作 |', '|---|---|---:|---:|---:|']
    for key, label in LABELS.items():
        if key in loaded:
            for sp in splits:
                counts = loaded[key][sp]['by_operation_count']
                lines.append(f'| {label} | {sp} | ' + ' | '.join(
                    f"{counts[k]['correct']}/{counts[k]['tasks']}" if k in counts else '—' for k in ('1', '2', '3')) + ' |')

    lines += ['', '## 诊断：单步能力 vs 误差累积（B、C）', '',
              '单步正确率：以真实中间网格为输入，只执行第 k 步。首错步：硬串联时第一次与真实中间网格不一致的步。', '']
    for key in (('stepwise_final', 'hard'), ('stepwise_supervised', 'hard')):
        if key not in loaded:
            continue
        lines += [f'**{LABELS[key]}**', '', '| 划分 | 真实输入下各步单步正确率 | 硬串联首错步分布 |', '|---|---|---|']
        for sp in splits:
            e = loaded[key][sp]
            steps = '；'.join(f"{k} {v['correct']}/{v['tasks']}" for k, v in e['teacher_forced_step_accuracy'].items())
            first = '；'.join(f'{k} {v}' for k, v in e['first_error_step'].items())
            lines.append(f'| {sp} | {steps} | {first} |')
        lines.append('')

    opus_path = root / f'opus_seed{a.seed}' / 'results.json'
    if opus_path.exists():
        o = read_json(opus_path)
        opus_splits = splits + ('all',)
        lines += ['## Opus 5 写出的 concept 描述 → 各执行器（v1 抽样 268 题，不新调 API）', '',
                  f"可解析的描述 {o['parsed']}/{o['tasks']}（其余为拒答，计失败）。参照：程序精确执行 252/268（94.0%），"
                  'A 单步执行器 161/268（60.1%）。', '',
                  '| 执行器 | ' + ' | '.join(opus_splits) + ' |', '|---|' + '---:|' * len(opus_splits)]
        for variant in VARIANTS:
            for mode in MODES[variant]:
                key = f'{variant}:{mode}'
                if key in o:
                    lines.append(f'| {LABELS[(variant, mode)]} | ' + ' | '.join(
                        f"{o[key][sp]['correct']}/{o[key][sp]['tasks']}" for sp in opus_splits) + ' |')
        lines.append('')

    lines += ['## 判定规则（运行前写定）', '',
              '- C ≫ A 且 C ≫ D（尤其 ood_pair/ood_depth）：逐步执行结构本身带来组合泛化，可作为方法主体。',
              '- C ≈ D ≫ A：提升主要来自中间监督数据，而不是执行结构。',
              '- B ≈ A：没有中间监督时，逐步结构本身学不出正确的 primitive。',
              '- ood_param 仍低：单个 primitive 的未见参数组合不是逐步执行能解决的，需要改参数表示。', '',
              '## 边界', '',
              '- B 每次更新要展开全部步骤，计算量约为 A 的 1.6 倍；C、D 每次更新的前向次数与 A 相同。',
              '- C、D 使用了中间网格这一额外训练信号；只有合成数据或可执行程序才能免费提供。',
              '- 单 seed。', '',
              '## 复现', '', '```powershell']
    lines += [f'.venv/Scripts/python.exe -m arc_latent.stepwise_executor train --variant {v} --seed {a.seed}' for v in VARIANTS[:3]]
    lines += [f'.venv/Scripts/python.exe -m arc_latent.stepwise_executor opus --seed {a.seed}',
              f'.venv/Scripts/python.exe -m arc_latent.stepwise_executor report --seed {a.seed}', '```', '']
    Path(a.report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.report)


# ---------------------------------------------------------------- controls: order / frontends / diagnose

def concept_run(a, seed):
    return Path(a.concept_run_base + ('' if seed == 0 else f'_seed{seed}'))


def single_shot_executor_path(a, seed):
    if SCHEMA.name != 'v1':
        return Path(a.out_root) / f'single_shot_seed{seed}' / 'executor.pt'
    return Path(a.single_shot_run) / 'executor.pt' if seed == 0 else concept_run(a, seed) / 'executor.pt'


def run_order(a):
    """Correct vs shuffled primitive order for the shared stepwise executor (evaluation only)."""
    device = torch.device(a.device)
    annotations, rows, ids, parts = load_split_data(a)
    by_id = {r['task_id']: r for r in rows}
    splits = ('test', 'ood_pair', 'ood_depth')
    data = build_steps([by_id[t] for sp in splits for t in parts[sp]], annotations, a.side)
    mode = MODES[a.order_variant][-1]
    results = {}
    for seed in a.seeds:
        executors = load_executors(Path(a.out_root) / f'{a.order_variant}_seed{seed}' / 'executor.pt', device)
        seed_results = {}
        for split in splits:
            tids = limited([t for t in parts[split] if len(data[t]['steps']) >= 2], a)
            shuffled, meta, counts = {}, {}, Counter()
            for t in tids:
                steps, query = data[t]['steps'], by_id[t]['test'][0]
                for perm in itertools.permutations(range(len(steps))):
                    if perm == tuple(range(len(steps))):
                        continue
                    order = [steps[i] for i in perm]
                    try:
                        program = program_in_order(query['input'], order)
                    except ValueError:
                        counts['program_invalid'] += 1
                        continue
                    if program.tolist() == query['output']:
                        counts['commutative'] += 1
                        continue
                    key = f"{t}|{''.join(map(str, perm))}"
                    shuffled[key] = {'x': data[t]['query'][0], 'vector': data[t]['vector'], 'steps': order,
                                     'gold': canvas(program.tolist(), a.side)}
                    meta[key] = (t, '+'.join(operations(data[t]['vector'])))
            tasks = sorted({meta[k][0] for k in shuffled})
            correct_pred = predict(executors, {t: query_items(data, [t])[t] for t in tasks}, device, mode)
            shuffled_pred = predict(executors, shuffled, device, mode)
            gold_hit = {t: torch.equal(correct_pred[t], data[t]['query'][-1]) for t in tasks}
            by_signature = defaultdict(Counter)
            for k in shuffled:
                t, sig = meta[k]
                c = by_signature[sig]
                c['instances'] += 1
                c['shuffled_matches_correct_answer'] += int(torch.equal(shuffled_pred[k], data[t]['query'][-1]))
                c['shuffled_faithful_to_given_order'] += int(torch.equal(shuffled_pred[k], shuffled[k]['gold']))
            for t in tasks:
                by_signature[meta[next(k for k in shuffled if meta[k][0] == t)][1]]['tasks'] += 1
                by_signature['+'.join(operations(data[t]['vector']))]['correct_order_correct'] += int(gold_hit[t])
            n = max(len(shuffled), 1)
            seed_results[split] = {
                'tasks_with_2plus_steps': len(tids), 'tasks_with_noncommutative_permutation': len(tasks),
                'noncommutative_instances': len(shuffled), 'commutative_instances': counts['commutative'],
                'program_invalid_instances': counts['program_invalid'],
                'correct_order_accuracy': sum(gold_hit.values()) / max(len(tasks), 1),
                'shuffled_order_matches_correct_answer': sum(
                    torch.equal(shuffled_pred[k], data[meta[k][0]]['query'][-1]) for k in shuffled) / n,
                'shuffled_order_faithful': sum(torch.equal(shuffled_pred[k], shuffled[k]['gold']) for k in shuffled) / n,
                'by_signature': {k: dict(v) for k, v in sorted(by_signature.items())}}
            print(seed, split, {k: v for k, v in seed_results[split].items() if k != 'by_signature'}, flush=True)
        results[str(seed)] = seed_results
    name = 'order.json' if a.order_variant == 'stepwise_final' else f'order_{a.order_variant}.json'
    write_json(Path(a.out_root) / 'controls' / name, results)


def run_frontends(a):
    """Exact / text / visual concept predictions executed by the stepwise executor (evaluation only)."""
    device = torch.device(a.device)
    annotations, rows, ids, parts = load_split_data(a)
    by_id = {r['task_id']: r for r in rows}
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    eval_ids = {sp: limited(parts[sp], a) for sp in splits}
    data = build_steps([by_id[t] for sp in splits for t in eval_ids[sp]], annotations, a.side)
    results = {}
    for seed in a.seeds:
        executors = load_executors(Path(a.out_root) / f'stepwise_final_seed{seed}' / 'executor.pt', device)
        per_task = {r['task_id']: r for r in read_json(concept_run(a, seed) / 'per_task.json')}
        seed_results = {}
        for source in ('exact', 'text_concept_first', 'visual_concept'):
            items = {}
            for sp in splits:
                for t in eval_ids[sp]:
                    vec = data[t]['vector'] if source == 'exact' else tuple(per_task[t]['predicted_vectors'][source])
                    items[t] = {'x': data[t]['query'][0], 'vector': vec, 'steps': decompose(vec), 'gold': data[t]['query'][-1]}
            entry = {}
            for mode in ('soft', 'hard'):
                correct, _, _ = evaluate(executors, items, device, mode)
                entry[f'stepwise_{mode}'] = {sp: summarize([correct[t] for t in eval_ids[sp]], eval_ids[sp], annotations)
                                             for sp in splits}
            single_key = 'formal' if source == 'exact' else source
            entry['single_shot'] = {sp: summarize([per_task[t]['correct'][single_key] for t in eval_ids[sp]],
                                                  eval_ids[sp], annotations) for sp in splits}
            if source != 'exact':
                entry['vector_exact'] = {sp: float(np.mean([tuple(per_task[t]['predicted_vectors'][source])
                                                            == data[t]['vector'] for t in eval_ids[sp]])) for sp in splits}
            seed_results[source] = entry
            print(seed, source, {m: {sp: round(entry[m][sp]['task_exact'], 3) for sp in splits}
                                 for m in ('single_shot', 'stepwise_soft', 'stepwise_hard')}, flush=True)
        results[str(seed)] = seed_results
    write_json(Path(a.out_root) / 'controls' / 'frontends.json', results)


def aggregate_diagnostics(transitions, tasks):
    """transitions: {tid, family, step, A_ok, B_ok}; tasks: {tid, signature, steps, A_full, B_full}."""
    by_family = defaultdict(Counter)
    step_ok = defaultdict(dict)
    for r in transitions:
        f = by_family[r['family']]
        f['transitions'] += 1
        f['A_primitive_correct'] += int(r['A_ok'])
        f['B_step_correct'] += int(r['B_ok'])
        step_ok[r['tid']][r['step']] = (r['A_ok'], r['B_ok'])
    by_signature = defaultdict(Counter)
    for t in tasks:
        c = by_signature[t['signature']]
        steps = step_ok[t['tid']]
        a_all = all(steps[k][0] for k in range(t['steps']))
        c['tasks'] += 1
        c['A_full_correct'] += int(t['A_full'])
        c['B_full_correct'] += int(t['B_full'])
        c['A_all_primitives_correct'] += int(a_all)
        c['A_all_primitives_correct_but_full_wrong'] += int(a_all and not t['A_full'])
        c['B_all_steps_correct'] += int(all(steps[k][1] for k in range(t['steps'])))
        for k in range(t['steps']):
            c[f'A_primitive{k + 1}_correct'] += int(steps[k][0])
            c[f'B_step{k + 1}_correct'] += int(steps[k][1])
    return {'by_family': {k: dict(v) for k, v in sorted(by_family.items())},
            'by_signature': {k: dict(v) for k, v in sorted(by_signature.items())}}


def run_diagnose(a):
    """Primitive-level success of the single-shot (A) and stepwise (B) executors (evaluation only)."""
    device = torch.device(a.device)
    annotations, rows, ids, parts = load_split_data(a)
    by_id = {r['task_id']: r for r in rows}
    splits = ('ood_pair', 'ood_depth')
    eval_ids = {sp: limited(parts[sp], a) for sp in splits}
    data = build_steps([by_id[t] for sp in splits for t in eval_ids[sp]], annotations, a.side)
    results = {}
    for seed in a.seeds:
        single = load_executors(single_shot_executor_path(a, seed), device)
        stepwise = load_executors(Path(a.out_root) / f'stepwise_final_seed{seed}' / 'executor.pt', device)
        seed_results = {}
        for sp in splits:
            tids = eval_ids[sp]
            items = query_items(data, tids)
            a_full, _, _ = evaluate(single, items, device, 'single')
            b_full, _, _ = evaluate(stepwise, items, device, 'hard')
            pairs = [(t, k) for t in tids for k in range(len(data[t]['steps']))]
            transitions = []
            with torch.no_grad():
                for i in range(0, len(pairs), 256):
                    chunk = pairs[i:i + 256]
                    src = torch.stack([data[t]['query'][k] for t, k in chunk]).to(device)
                    tgt = torch.stack([data[t]['query'][k + 1] for t, k in chunk]).to(device)
                    steps = [data[t]['steps'][k] for t, k in chunk]
                    a_ok = (apply_step(single, src, steps, 'hard', device).argmax(1) == tgt).flatten(1).all(1)
                    b_ok = (apply_step(stepwise, src, steps, 'hard', device).argmax(1) == tgt).flatten(1).all(1)
                    transitions += [{'tid': t, 'family': FAMILIES[family_index(s)], 'step': k, 'A_ok': bool(x), 'B_ok': bool(y)}
                                    for (t, k), s, x, y in zip(chunk, steps, a_ok.tolist(), b_ok.tolist())]
            tasks = [{'tid': t, 'signature': '+'.join(operations(data[t]['vector'])), 'steps': len(data[t]['steps']),
                      'A_full': a_full[t], 'B_full': b_full[t]} for t in tids]
            seed_results[sp] = aggregate_diagnostics(transitions, tasks)
        results[str(seed)] = seed_results
        print('diagnosed seed', seed, flush=True)
    write_json(Path(a.out_root) / 'controls' / 'diagnose.json', results)


def step_label(step):
    return SCHEMA.step_label(step)


def load_extension_rows(visual_path, annotations_path):
    annotations = {r['task_id']: r for r in read_json(annotations_path)}
    rows = read_json(visual_path)
    if {r['task_id'] for r in rows} != set(annotations):
        raise ValueError('extension visual and annotation task IDs differ')
    return annotations, rows


@torch.no_grad()
def task_level_records(single, stepwise, data, tids, device, batch=256):
    """Per task: single-shot full accuracy, single-shot local competence on every primitive (gold intermediate
    inputs), stepwise predicted-chain accuracy, stepwise teacher-forced steps, and stepwise with only the last
    step executed on the gold intermediate state."""
    records = {}
    groups = defaultdict(list)
    for t in tids:
        groups[len(data[t]['steps'])].append(t)
    for k, group in groups.items():
        for i in range(0, len(group), batch):
            chunk = group[i:i + batch]
            inter = [torch.stack([data[t]['query'][s] for t in chunk]).to(device) for s in range(k + 1)]
            steps = [[data[t]['steps'][s] for t in chunk] for s in range(k)]
            exact = lambda logits, target: (logits.argmax(1) == target).flatten(1).all(1)
            token = single[0].rule_token(onehot_slots([data[t]['vector'] for t in chunk]).to(device))
            a_full = exact(single[0].execute(inter[0], token), inter[k])
            a_local = torch.ones(len(chunk), dtype=torch.bool, device=device)
            b_tf = torch.ones_like(a_local)
            cur = inter[0]
            for s in range(k):
                a_local &= exact(apply_step(single, inter[s], steps[s], 'hard', device), inter[s + 1])
                b_tf &= exact(apply_step(stepwise, inter[s], steps[s], 'hard', device), inter[s + 1])
                cur = apply_step(stepwise, cur, steps[s], 'hard', device).argmax(1)
            b_full = (cur == inter[k]).flatten(1).all(1)
            b_oracle_last = exact(apply_step(stepwise, inter[k - 1], steps[k - 1], 'hard', device), inter[k])
            for j, t in enumerate(chunk):
                records[t] = {'steps': k, 'signature': '+'.join(step_label(s) for s in data[t]['steps']),
                              'family_signature': '+'.join('/'.join(operations(s)) for s in data[t]['steps']),
                              'contains_crop': 'crop' in operations(data[t]['vector']),
                              'A_full': bool(a_full[j]), 'A_local_all': bool(a_local[j]), 'B_full': bool(b_full[j]),
                              'B_teacher_forced_all': bool(b_tf[j]), 'B_oracle_last_step': bool(b_oracle_last[j])}
    return records


METRICS = ('A_local_all', 'A_full', 'B_full', 'B_teacher_forced_all', 'B_oracle_last_step')


def pool_records(records_by_seed, key):
    """Pool per-task records over seeds, grouped by ``key`` (a record field); returns counts and rates."""
    pooled = defaultdict(Counter)
    for records in records_by_seed:
        for r in records.values():
            c = pooled[r[key]]
            c['n'] += 1
            for m in METRICS:
                c[m] += int(r[m])
    out = {}
    for group, c in pooled.items():
        rates = {m: c[m] / c['n'] for m in METRICS}
        out[group] = {'n': c['n'], **rates, 'composition_gap': rates['A_local_all'] - rates['A_full']}
    return out


def run_attribution_diagnose(a):
    """Task-level local competence / composition / error-propagation records (evaluation only)."""
    device = torch.device(a.device)
    annotations, rows, ids, parts = load_split_data(a)
    sets = {sp: ([r for r in rows if r['split'] == sp], annotations) for sp in ('test', 'ood_pair', 'ood_depth')}
    ext_visual, ext_ann = Path(a.depth_extension) / 'visual.json', Path(a.depth_extension) / 'annotations.json'
    if SCHEMA.name == 'v1' and ext_visual.exists():
        ext_annotations, ext_rows = load_extension_rows(ext_visual, ext_ann)
        for sp in sorted({r['split'] for r in ext_rows}):
            sets[sp] = ([r for r in ext_rows if r['split'] == sp], ext_annotations)
    family_pairs = SCHEMA.family_pairs
    seen_pairs = SCHEMA.seen_pairs()
    results = {'sets': {}, 'records': {}}
    for sp, (split_rows, split_annotations) in sets.items():
        split_rows = [r for r in split_rows if len(decompose(split_annotations[r['task_id']]['concept_vector'])) >= 2]
        split_rows = split_rows[:a.max_tasks_per_split] if a.max_tasks_per_split else split_rows
        data = build_steps(split_rows, split_annotations, a.side)
        tids = [r['task_id'] for r in split_rows]
        per_seed = []
        for seed in a.seeds:
            single = load_executors(single_shot_executor_path(a, seed), device)
            stepwise = load_executors(Path(a.out_root) / f'stepwise_final_seed{seed}' / 'executor.pt', device)
            records = task_level_records(single, stepwise, data, tids, device)
            for t, r in records.items():
                r['unseen_pairs'] = len(family_pairs(data[t]['vector']) - seen_pairs)
                r['unseen_pairs_crop'] = f"{r['unseen_pairs']}|{'crop' if r['contains_crop'] else 'no_crop'}"
            per_seed.append(records)
        results['records'][sp] = {str(s): r for s, r in zip(a.seeds, per_seed)}
        results['sets'][sp] = {'tasks': len(tids), 'by_signature': pool_records(per_seed, 'signature'),
                               'by_family': pool_records(per_seed, 'family_signature'),
                               'by_crop': pool_records(per_seed, 'contains_crop'),
                               'by_unseen_pairs_crop': pool_records(per_seed, 'unseen_pairs_crop'),
                               'overall': pool_records([{t: {**r, 'all': 'all'} for t, r in rec.items()} for rec in per_seed], 'all')['all'],
                               'overall_per_seed': [pool_records([{t: {**r, 'all': 'all'} for t, r in rec.items()}], 'all')['all']
                                                    for rec in per_seed]}
        print(sp, {m: round(results['sets'][sp]['overall'][m], 3) for m in METRICS}, flush=True)
    write_json(Path(a.out_root) / 'controls' / 'attribution_diagnose.json', results)
    plot_composition_gap(results, Path(a.figure_dir), min_n=a.min_group_tasks)


def plot_composition_gap(results, figure_dir, min_n=3):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    surface, ink, ink_secondary, grid = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3de'
    # Categorical slots 2 and 1 of the dataviz reference palette (validated: chroma, CVD and contrast pass).
    single_color, stepwise_color = '#eb6834', '#2a78d6'
    from collections import Counter as _Counter
    from matplotlib.lines import Line2D

    size = lambda count: 12 + 12 * count  # marker area grows with the number of combinations at a point
    groups = {sp: {k: v for k, v in results['sets'].get(sp, {}).get('by_signature', {}).items() if v['n'] >= min_n}
              for sp in ('ood_pair', 'ood_depth')}
    total = sum(len(g) for g in groups.values())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9), dpi=200, sharey=True)
    fig.patch.set_facecolor(surface)
    for ax, (metric, color, label) in zip(axes, (('A_full', single_color, 'Single-shot executor'),
                                                 ('B_full', stepwise_color, 'Stepwise executor'))):
        ax.set_facecolor(surface)
        ax.plot([0, 1], [0, 1], color=grid, linewidth=1, zorder=0)
        for sp, marker in (('ood_pair', 'o'), ('ood_depth', 's')):
            counts = _Counter((round(v['A_local_all'], 3), round(v[metric], 3)) for v in groups[sp].values())
            ax.scatter([x for x, _ in counts], [y for _, y in counts], s=[size(c) for c in counts.values()],
                       marker=marker, color=color, alpha=.8, edgecolors=surface, linewidths=1, zorder=3, clip_on=False)
        ax.set_xlim(-.08, 1.1)
        ax.set_ylim(-.08, 1.1)
        ax.set_title(label, color=ink, fontsize=10, loc='left')
        ax.set_xlabel('Local primitive competence\n(single-shot executor, every primitive correct in isolation)',
                      color=ink, fontsize=8.5)
        ax.tick_params(colors=ink_secondary, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(grid)
        ax.grid(color=grid, linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Full-task accuracy', color=ink, fontsize=9)
    handles = [Line2D([], [], marker='o', linestyle='', color=ink_secondary, markersize=6, label='unseen pair (2 steps)'),
               Line2D([], [], marker='s', linestyle='', color=ink_secondary, markersize=6, label='unseen 3-step')]
    handles += [Line2D([], [], marker='o', linestyle='', markerfacecolor='none', markeredgecolor=ink_secondary,
                       markersize=size(c) ** .5, label=f'{c} combination{"s" if c > 1 else ""}') for c in (1, 5, 20)]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=7.5, frameon=False, labelcolor=ink,
               bbox_to_anchor=(.5, .0))
    seeds = len(next(iter(results['records'].values())))
    fig.suptitle(f'Composition gap across {total} unseen parameterized combinations ({seeds} seeds pooled)',
                 color=ink, fontsize=11, x=.02, ha='left')
    fig.tight_layout(rect=(0, .07, 1, .97))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(figure_dir / f'composition_gap.{ext}', facecolor=surface)
    plt.close(fig)


def flops_per_task(layers, forwards, dim=512, ff=2048, tokens=197):
    """Approximate forward FLOPs: 2 x dense parameters x tokens + attention score/mix terms, per executor pass."""
    dense = 4 * dim * dim + 2 * dim * ff
    return forwards * layers * (2 * dense * tokens + 2 * tokens * tokens * dim)


def executor_parameters(layers, base=302091, per_layer=3152384):
    return base + per_layer * layers


def run_report_attribution(a):
    root = Path(a.out_root)
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    seeds = [str(s) for s in a.seeds]
    rate = lambda v: f'{v:.1%}' if v is not None else '—'

    def seed_values(variant, mode):
        runs = [root / f'{variant}_seed{s}' / 'results.json' for s in seeds]
        runs = [p for p in runs if p.exists()]
        return {sp: [read_json(p)[sp][mode]['task_exact'] for p in runs] for sp in splits}, len(runs)

    lines = ['# Attribution：逐步执行的收益来自哪里？', '',
             'v1 可组合 concept 数据，精确 concept 输入。除注明外为 3 seed 均值 ± 样本标准差（%）。不调用 API。', '',
             '## 1. 主表：只改表示或计算方式', '',
             '| 方法 | 执行器前向次数 / 题 | 参数量 | 约计 GFLOPs（2 步 / 3 步题） | seed | ' + ' | '.join(splits) + ' |',
             '|---|---|---:|---:|---:|' + '---:|' * len(splits)]
    rows = []
    single_runs = [Path(a.single_shot_run) / 'results.json'] + [Path(a.concept_run_base + f'_seed{s}') / 'results.json' for s in (1, 2)]
    single_vals = {sp: [] for sp in splits}
    for i, p in enumerate(single_runs):
        r = read_json(p)
        for sp in splits:
            single_vals[sp].append(r[sp]['exact']['task_exact'] if i == 0 else r[sp]['formal']['task_exact'])
    gf = lambda layers, f2, f3: f'{flops_per_task(layers, f2) / 1e9:.1f} / {flops_per_task(layers, f3) / 1e9:.1f}'
    rows.append(('单步：完整 token，一次前向（4 层）', '1', executor_parameters(4), gf(4, 1, 1), single_vals, 3))
    for layers in (8, 12):
        p = Path(a.attribution_root) / f'oneshot_L{layers}' / 'onehot_seed0' / 'results.json'
        if p.exists():
            r = read_json(p)
            rows.append((f'单步：完整 token，一次前向（{layers} 层）', '1', executor_parameters(layers), gf(layers, 1, 1),
                         {sp: [r[sp]['exact']['task_exact']] for sp in splits}, 1))
    for variant, label, forwards, mode in (('recurrent_whole', '完整 token 循环 K 次（K = primitive 数）', 'K', 'soft'),
                                           ('sequence_oneshot', 'primitive token 序列，一次前向', '1', 'sequence'),
                                           ('stepwise_final', '按 primitive 逐步执行（共享执行器）', 'K', 'soft')):
        vals, n = seed_values(variant, mode)
        if n:
            f2, f3 = (2, 3) if forwards == 'K' else (1, 1)
            extra = 5 * 512 if variant == 'sequence_oneshot' else 0
            rows.append((label, forwards, executor_parameters(4) + extra, gf(4, f2, f3), vals, n))
    for label, forwards, params, flops, vals, n in rows:
        lines.append(f'| {label} | {forwards} | {params / 1e6:.1f}M | {flops} | {n} | ' + ' | '.join(mean_std(vals[sp]) for sp in splits) + ' |')
    lines += ['', 'GFLOPs 为解析估算（每次执行器前向：197 个 token，512 维，每层 2×稠密参数×token 数 + 注意力项），只作量级对照。', '',
              '判定：',
              '- 完整 token 循环在 ood_pair/ood_depth 仍接近单步 → 收益不是来自多算几次，而是来自按 primitive 分解执行；达到 75–85 → 需改为"迭代计算本身起作用"。',
              '- primitive 序列一次前向远低于逐步执行 → 把程序显式表示出来还不够，计算必须按程序展开；接近逐步 → 显式 primitive 边界已足够。',
              '- 更深的单步执行器（与 2 步 / 3 步逐步执行的深度相当）仍远低于逐步执行 → 收益不是有效深度或推理计算量。', '']

    order_seq = root / 'controls' / 'order_sequence_oneshot.json'
    order_b = root / 'controls' / 'order.json'
    if order_seq.exists() and order_b.exists():
        oq, ob = read_json(order_seq), read_json(order_b)
        lines += ['## 2. 打乱 primitive 顺序（只统计打乱后程序结果不同的排列）', '',
                  '| 划分 | 方法 | 正确顺序答对 | 打乱后仍输出原答案 | 打乱后忠实执行 |', '|---|---|---:|---:|---:|']
        for sp in ('ood_pair', 'ood_depth'):
            for name, o in (('primitive 序列一次前向', oq), ('逐步执行', ob)):
                vals = [o[s][sp] for s in seeds if s in o]
                lines.append(f'| {sp} | {name} | ' + ' | '.join(mean_std([v[m] for v in vals]) for m in
                             ('correct_order_accuracy', 'shuffled_order_matches_correct_answer', 'shuffled_order_faithful')) + ' |')
        lines.append('')

    diag_path = root / 'controls' / 'attribution_diagnose.json'
    if diag_path.exists():
        d = read_json(diag_path)
        names = {'test': '2 步（已见组合，test）', 'ood_pair': '2 步（含 1 个未见操作对）',
                 'ood_depth': '3 步（操作对都见过）', 'ood_depth4_strict': '4 步（操作对都见过，全部含 crop）',
                 'ood_depth4': '4 步（可含未见操作对）', 'ood_depth5': '5 步（可含未见操作对，全部含 crop）'}
        lines += ['## 3. 局部能力、组合与误差传播（3 seed 合计）', '',
                  'A = 单步执行器，B = 逐步执行器。局部能力：A 在真实中间输入上把每个 primitive 单独执行都对。'
                  '真实中间状态：B 前面各步用真实中间网格，只执行最后一步。', '',
                  '| 集合 | 题数 | A 局部能力 | A 整题 | composition gap | B 预测串联整题 | B 最后一步真实输入 | B 各步单独都对 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for sp, name in names.items():
            if sp not in d['sets']:
                continue
            o = d['sets'][sp]['overall']
            lines.append(f"| {name} | {d['sets'][sp]['tasks']} | {rate(o['A_local_all'])} | {rate(o['A_full'])} | "
                         f"{o['composition_gap'] * 100:.1f} | {rate(o['B_full'])} | {rate(o['B_oracle_last_step'])} | {rate(o['B_teacher_forced_all'])} |")
        lines += ['', '按是否含 crop 拆开（crop 本身是弱 primitive）：', '',
                  '| 集合 | 含 crop | 题数（×seed） | A 局部能力 | A 整题 | B 预测串联 | B 最后一步真实输入 |', '|---|---|---:|---:|---:|---:|---:|']
        for sp, name in names.items():
            if sp not in d['sets']:
                continue
            for crop, v in sorted(d['sets'][sp]['by_crop'].items()):
                lines.append(f"| {name} | {'是' if crop in (True, 'True', 'true') else '否'} | {v['n']} | {rate(v['A_local_all'])} | "
                             f"{rate(v['A_full'])} | {rate(v['B_full'])} | {rate(v['B_oracle_last_step'])} |")
        lines += ['', '按"未见操作对个数 × 是否含 crop"分层（链长扩展的主表；v1 的留出操作对使 5 步组合必然含未见操作对且含 crop）：', '',
                  '| 集合 | 未见操作对 | 含 crop | 题数（×seed） | A 局部能力 | A 整题 | B 预测串联 | B 最后一步真实输入 | B 各步单独都对 |',
                  '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for sp, name in names.items():
            if sp not in d['sets'] or 'by_unseen_pairs_crop' not in d['sets'][sp]:
                continue
            for key, v in sorted(d['sets'][sp]['by_unseen_pairs_crop'].items()):
                unseen, crop = key.split('|')
                lines.append(f"| {name} | {unseen} | {'是' if crop == 'crop' else '否'} | {v['n']} | {rate(v['A_local_all'])} | "
                             f"{rate(v['A_full'])} | {rate(v['B_full'])} | {rate(v['B_oracle_last_step'])} | {rate(v['B_teacher_forced_all'])} |")
        lines += ['', '### composition gap 最大的带参数组合（未见组合，题数×seed ≥ 3）', '',
                  '| 集合 | 组合 | 题数（×seed） | A 局部能力 | A 整题 | gap | B 整题 |', '|---|---|---:|---:|---:|---:|---:|']
        groups = [(sp, k, v) for sp in ('ood_pair', 'ood_depth') if sp in d['sets']
                  for k, v in d['sets'][sp]['by_signature'].items() if v['n'] >= a.min_group_tasks]
        for sp, k, v in sorted(groups, key=lambda g: -g[2]['composition_gap'])[:15]:
            lines.append(f"| {sp} | {k} | {v['n']} | {rate(v['A_local_all'])} | {rate(v['A_full'])} | "
                         f"{v['composition_gap'] * 100:.1f} | {rate(v['B_full'])} |")
        lines += ['', '![composition gap](figures/composition_gap.png)', '',
                  '左：单步执行器（橙色），右：逐步执行器（蓝色），横轴相同（单步执行器的局部能力）。每个标记是落在同一坐标的'
                  '带参数未见组合（题数×seed ≥ 3），面积表示组合数；圆 = 未见两两组合，方块 = 三步组合；灰色对角线 = 整题正确率等于局部能力。'
                  '左图右下角（单个 primitive 都会、单步组合不会）的组合，在右图中被拉到上方。已见组合（test）的 composition gap 仅 3.0，见上表。', '']

    lines += ['## 复现', '', '```powershell',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor train --variant recurrent_whole --seed 0   # 1、2 同理',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor train --variant sequence_oneshot --seed 0  # 1、2 同理',
              '.venv/Scripts/python.exe -m arc_latent.representation_controls executor --representation onehot --layers 8 --seed 0 --out-root runs/stepwise_attribution/oneshot_L8',
              '.venv/Scripts/python.exe -m arc_latent.representation_controls executor --representation onehot --layers 12 --seed 0 --out-root runs/stepwise_attribution/oneshot_L12',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor order --order-variant sequence_oneshot --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.prepare_depth_extension',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor attribution_diagnose --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor report_attribution --seeds 0 1 2', '```', '']
    Path(a.attribution_report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.attribution_report)


def mean_std(values):
    arr = np.array(values, dtype=float) * 100
    return f'{arr.mean():.1f} ± {arr.std(ddof=1) if len(arr) > 1 else 0:.1f}' if len(arr) else '—'


def run_report_controls(a):
    root = Path(a.out_root)
    splits = ('test', 'ood_param', 'ood_pair', 'ood_depth')
    seeds = [str(s) for s in a.seeds]
    lines = ['# 逐步执行的补充对照：提升是不是只因为"把任务拆成了简单步骤"？', '',
             'v1 可组合 concept 数据。除注明外为 3 seed 均值 ± 样本标准差（%）。不调用 API。', '']

    # 1. shared vs separate
    lines += ['## 1. 共享执行器 vs 每类 primitive 独立执行器（精确 concept）', '',
              '| 变体 | 参数量 | ' + ' | '.join(splits) + ' | seed 数 |', '|---|---:|' + '---:|' * len(splits) + '---:|']
    for variant, label in (('stepwise_final', '共享执行器（B）'), ('stepwise_separate', '每类 primitive 独立执行器')):
        runs = [root / f'{variant}_seed{s}' for s in seeds if (root / f'{variant}_seed{s}' / 'results.json').exists()]
        if not runs:
            continue
        params = read_json(runs[0] / 'protocol.json').get('parameters')
        for mode in ('soft', 'hard'):
            vals = {sp: [read_json(r / 'results.json')[sp][mode]['task_exact'] for r in runs] for sp in splits}
            lines.append(f"| {label}（{'软' if mode == 'soft' else '硬'}串联） | {params or '约 12.9M'} | "
                         + ' | '.join(mean_std(vals[sp]) for sp in splits) + f' | {len(runs)} |')
    sep = root / 'stepwise_separate_seed0' / 'protocol.json'
    if sep.exists():
        fam = read_json(sep)['train_transitions_per_family']
        lines += ['', '各类独立执行器在 train 中分到的 primitive 转移数：' + '、'.join(f'{k} {v}' for k, v in fam.items()) + '。']
    lines += ['', '判定：共享 ≈ 独立 → 共享执行器可复用，无需按操作建模块；共享 ≫ 独立 → 共享本身带来泛化；独立 ≫ 共享 → 共享有代价。', '']

    # 2. order
    order_path = root / 'controls' / 'order.json'
    if order_path.exists():
        o = read_json(order_path)
        lines += ['## 2. 正确顺序 vs 打乱顺序（共享逐步执行器，硬串联，只评价）', '',
                  '只统计打乱后程序结果与正确答案不同的"不可交换"排列。忠实执行率：模型输出等于"程序按打乱后的顺序执行"的结果。'
                  '单步执行器的输入是无序槽位向量，不存在顺序维度，因此不参与本实验。', '',
                  '| 划分 | 不可交换排列数（seed 0） | 正确顺序：答对 | 打乱顺序：仍输出正确答案 | 打乱顺序：忠实执行 |',
                  '|---|---:|---:|---:|---:|']
        for sp in ('test', 'ood_pair', 'ood_depth'):
            vals = [o[s][sp] for s in seeds if s in o]
            if vals:
                lines.append(f"| {sp} | {vals[0]['noncommutative_instances']}（可交换 {vals[0]['commutative_instances']}，"
                             f"程序报错 {vals[0]['program_invalid_instances']}） | "
                             + ' | '.join(mean_std([v[m] for v in vals]) for m in
                                          ('correct_order_accuracy', 'shuffled_order_matches_correct_answer',
                                           'shuffled_order_faithful')) + ' |')
        if '0' in o:
            lines += ['', 'ood_pair 按操作对（seed 0）：', '', '| 操作对 | 不可交换排列 | 打乱后仍输出正确答案 | 打乱后忠实执行 |',
                      '|---|---:|---:|---:|']
            for sig, c in o['0']['ood_pair']['by_signature'].items():
                if c.get('instances'):
                    lines.append(f"| {sig} | {c['instances']} | {c['shuffled_matches_correct_answer']} | {c['shuffled_faithful_to_given_order']} |")
        lines += ['', '判定：正确顺序高、打乱后"仍输出正确答案"低而"忠实执行"高 → 模型在按给定规格逐步执行，而非把 primitive 当无序集合。', '']

    # 3. frontends
    fe_path = root / 'controls' / 'frontends.json'
    if fe_path.exists():
        f = read_json(fe_path)
        lines += ['## 3. 任务识别 → 任务表示 → 执行：各入口接单步 / 逐步执行器', '',
                  '| 入口 | concept 向量全对（test / ood_pair / ood_depth） | 执行器 | ' + ' | '.join(splits) + ' |',
                  '|---|---|---|' + '---:|' * len(splits)]
        names = {'exact': '精确 concept', 'text_concept_first': '标准文本 → concept', 'visual_concept': '视觉 → concept'}
        for source, name in names.items():
            entries = [f[s][source] for s in seeds if s in f]
            if not entries:
                continue
            vec = '—' if source == 'exact' else ' / '.join(mean_std([e['vector_exact'][sp] for e in entries])
                                                           for sp in ('test', 'ood_pair', 'ood_depth'))
            for key, label in (('single_shot', '单步 A'), ('stepwise_soft', '逐步 B（软）'), ('stepwise_hard', '逐步 B（硬）')):
                lines.append(f'| {name} | {vec} | {label} | ' + ' | '.join(
                    mean_std([e[key][sp]['task_exact'] for e in entries]) for sp in splits) + ' |')
        opus = [read_json(root / f'opus_seed{s}' / 'results.json') for s in seeds if (root / f'opus_seed{s}' / 'results.json').exists()]
        if opus:
            lines += ['', f'Opus 5 写出的描述（268 题）→ 逐步 B（软串联），{len(opus)} seed：' + '、'.join(
                f"{sp} {mean_std([o['stepwise_final:soft'][sp]['task_exact'] for o in opus])}" for sp in splits + ('all',))
                      + '；程序精确执行 94.0%，单步 A 60.1%。']
        lines += ['', '判定：精确 concept 已高而视觉/文本入口低 → 组合执行基本解决，主要瓶颈转移到任务识别。', '']

    # 4. diagnose
    dg_path = root / 'controls' / 'diagnose.json'
    if dg_path.exists():
        d = read_json(dg_path)
        lines += ['## 4. primitive 层面：单个 primitive 会不会，组合起来会不会', '',
                  '用评价题的真实中间网格（只用于诊断）。A = 单步执行器，把单个 primitive 当作单操作任务执行；B = 逐步执行器的该步。3 seed 合计。', '']
        for sp in ('ood_pair', 'ood_depth'):
            fam_total, sig_total = defaultdict(Counter), defaultdict(Counter)
            for s in seeds:
                if s not in d:
                    continue
                for k, v in d[s][sp]['by_family'].items():
                    fam_total[k].update(v)
                for k, v in d[s][sp]['by_signature'].items():
                    sig_total[k].update(v)
            ratio = lambda c, n: f'{c / n:.1%}' if n else '—'
            lines += [f'**{sp}：按 primitive 类别**', '', '| primitive | 转移数 | A 单独执行正确 | B 该步正确 |', '|---|---:|---:|---:|']
            for k, v in fam_total.items():
                lines.append(f"| {k} | {v['transitions']} | {ratio(v['A_primitive_correct'], v['transitions'])} | "
                             f"{ratio(v['B_step_correct'], v['transitions'])} |")
            lines += ['', f'**{sp}：按操作组合**', '',
                      '| 组合 | 题数 | A 各 primitive 单独都对 | 其中 A 整题仍错 | A 整题 | B 各步都对 | B 整题 |', '|---|---:|---:|---:|---:|---:|---:|']
            shown = sorted(sig_total.items(), key=lambda kv: -kv[1]['tasks'])[:12]
            for k, v in shown:
                n = v['tasks']
                lines.append(f"| {k} | {n} | {ratio(v['A_all_primitives_correct'], n)} | "
                             f"{ratio(v['A_all_primitives_correct_but_full_wrong'], v['A_all_primitives_correct'])} | "
                             f"{ratio(v['A_full_correct'], n)} | {ratio(v['B_all_steps_correct'], n)} | {ratio(v['B_full_correct'], n)} |")
            lines.append('')
        lines += ['判定：A 单独执行各 primitive 基本都对、组合却错，而 B 能组合 → 失败在组合执行，而非 primitive 本身。', '']

    # 5. composer
    composer = Path(a.composer_run) / 'results.json'
    if composer.exists():
        c = read_json(composer)
        rc = Path(a.representation_frontend) / 'results.json'
        r = read_json(rc) if rc.exists() else {}
        single = read_json(Path(a.single_shot_run) / 'results.json')
        pct = lambda e: f"{e['task_exact']:.1%}" if e else '—'
        lines += ['## 5. 连续 slot 表示 + 学习的组合器 G（Transformer），仍单步执行（seed 0）', '',
                  '| 表示 / 入口 | ' + ' | '.join(splits) + ' |', '|---|' + '---:|' * len(splits),
                  '| 精确 concept：相加式组合（A） | ' + ' | '.join(pct(single[sp]['exact']) for sp in splits) + ' |',
                  '| 精确 concept：Transformer 组合器 G | ' + ' | '.join(pct(c['executor'][sp]) for sp in splits) + ' |']
        for kind, source, label in (('text', 'first', '文本'), ('visual', 'demos', '视觉')):
            key_r = f'{kind}:slot_continuous:{source}'
            if f'{key_r}|test' in r:
                lines.append(f'| {label}：逐槽连续 → 相加 | ' + ' | '.join(pct(r[f'{key_r}|{sp}']) for sp in splits) + ' |')
                lines.append(f'| {label}：逐槽连续 → 吸附 → 相加 | ' + ' | '.join(
                    f"{r[f'{key_r}|{sp}']['snapped_task_exact']:.1%}" for sp in splits) + ' |')
            key_c = f'{kind}:{source}'
            if f'{key_c}|test' in c['frontends']:
                lines.append(f'| {label}：逐槽连续 → G | ' + ' | '.join(pct(c['frontends'][f'{key_c}|{sp}']) for sp in splits) + ' |')
                lines.append(f'| {label}：逐槽连续 → 吸附 → G | ' + ' | '.join(
                    f"{c['frontends'][f'{key_c}|{sp}']['snapped_task_exact']:.1%}" for sp in splits) + ' |')
        lines += ['', '判定：G 下连续预测在 OOD 仍差 → 离散化是关键；G 下连续也好 → 分解 + 组合式编码比离散更重要。', '']

    lines += ['## 复现', '', '```powershell',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor train --variant stepwise_separate --seed 0  # 1、2 同理',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor order --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor frontends --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor opus --seed 1  # 2 同理',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor diagnose --seeds 0 1 2',
              '.venv/Scripts/python.exe -m arc_latent.concept_composer --seed 0',
              '.venv/Scripts/python.exe -m arc_latent.stepwise_executor report_controls --seeds 0 1 2', '```', '']
    Path(a.controls_report).write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote', a.controls_report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'opus', 'report', 'order', 'frontends', 'diagnose', 'report_controls',
                                        'attribution_diagnose', 'report_attribution'])
    p.add_argument('--schema', choices=('v1', 'v2'), default='v1')
    p.add_argument('--depth-extension', default='data/synthetic_concepts_v1_depth45')
    p.add_argument('--attribution-root', default='runs/stepwise_attribution')
    p.add_argument('--attribution-report', default='reports/STEPWISE_ATTRIBUTION_ZH.md')
    p.add_argument('--figure-dir', default='reports/figures')
    p.add_argument('--min-group-tasks', type=int, default=3)
    p.add_argument('--variant', choices=VARIANTS, default='stepwise_supervised')
    p.add_argument('--order-variant', choices=('stepwise_final', 'sequence_oneshot'), default='stepwise_final')
    p.add_argument('--visual', default='data/synthetic_concepts_v1/visual.json')
    p.add_argument('--annotations', default='data/synthetic_concepts_v1/annotations.json')
    p.add_argument('--single-shot-run', default='runs/representation_controls/onehot_seed0')
    p.add_argument('--concept-run-base', default='runs/concept_rule_token_512_l4_extra20k')
    p.add_argument('--composer-run', default='runs/concept_composer/seed0')
    p.add_argument('--representation-frontend', default='runs/representation_controls/frontend_slot_continuous_seed0')
    p.add_argument('--opus-calls', default='runs/llm_api_opus5/calls.jsonl')
    p.add_argument('--out-root', default='runs/stepwise_executor')
    p.add_argument('--report', default='reports/STEPWISE_EXECUTOR_ZH.md')
    p.add_argument('--controls-report', default='reports/STEPWISE_CONTROLS_ZH.md')
    p.add_argument('--side', type=int, default=14)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--intermediate-weight', type=float, default=1.0)
    p.add_argument('--ss-decay-fraction', type=float, default=0.75)
    p.add_argument('--dist-match-lambda', type=float, default=5.0)
    p.add_argument('--dist-match-ref-tasks', type=int, default=64)
    p.add_argument('--dist-match-samples', type=int, default=512)
    p.add_argument('--max-tasks-per-split', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    set_schema(args.schema)
    {'train': run_train, 'opus': run_opus, 'report': run_report, 'order': run_order, 'frontends': run_frontends,
     'diagnose': run_diagnose, 'report_controls': run_report_controls,
     'attribution_diagnose': run_attribution_diagnose, 'report_attribution': run_report_attribution}[args.command](args)

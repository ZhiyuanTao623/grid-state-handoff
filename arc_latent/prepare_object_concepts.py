"""Object-level composable concepts: a harder synthetic ARC benchmark (v2).

A rule is one object step (selector + action) optionally followed by one whole-grid transform.
Concept vector slots (0 = not applied) are listed in ``CONCEPTS``. Objects are single-colour
components connected horizontally or vertically. A task is kept only when its four
demonstrations are explained by exactly one valid vector.
"""
from __future__ import annotations

import argparse
import itertools
import multiprocessing
import random
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

from .data import write_json
from .llm_describe import normalize

COLORS = tuple(str(c) for c in range(1, 10))
DIRECTIONS = ('left', 'right', 'up', 'down')
TRANSFORMS = ('rotate_90', 'rotate_180', 'rotate_270', 'reflect_vertical', 'reflect_horizontal',
              'reflect_main_diagonal', 'reflect_anti_diagonal')
# Slot order: selector, selector colour, action, recolour target, move direction, move amount, transform.
CONCEPTS = (
    ('selector', ('none', 'largest', 'smallest', 'touching_border', 'color')),
    ('selector_color', ('none',) + COLORS),
    ('action', ('none', 'delete', 'keep_only', 'recolor', 'move', 'outline', 'fill_bbox', 'crop')),
    ('target_color', ('none',) + COLORS),
    ('move_direction', ('none',) + DIRECTIONS),
    ('move_amount', ('none', '1', '2', '3')),
    ('grid_transform', ('none',) + TRANSFORMS),
)
NAMES = tuple(name for name, _ in CONCEPTS)
INDEX = {name: i for i, name in enumerate(NAMES)}
SELECTOR_OPTIONS = [(1, 0), (2, 0), (3, 0)] + [(4, c) for c in range(1, 10)]
ACTION_OPTIONS = ([(1, 0, 0, 0), (2, 0, 0, 0)] + [(3, t, 0, 0) for t in range(1, 10)]
                  + [(4, 0, d, k) for d in range(1, 5) for k in range(1, 4)]
                  + [(5, 0, 0, 0), (6, 0, 0, 0), (7, 0, 0, 0)])
CONSTRAINTS = (
    'selector and action are both nonzero (every rule has one object step)',
    'selector_color is nonzero exactly when selector = color',
    'target_color is nonzero exactly when action = recolor, and differs from selector_color',
    'move_direction and move_amount are nonzero exactly when action = move',
)
HELD_MOVES = {('right', '3'), ('left', '2'), ('up', '3'), ('down', '2')}
HELD_PAIRS = {frozenset(p) for p in (
    ('select_smallest', 'move'), ('select_touching_border', 'recolor'), ('select_largest', 'outline'),
    ('select_color', 'crop'), ('fill_bbox', 'rotate'), ('keep_only', 'reflect'))}
GRID_SIZE = (14, 22)
OBJECTS = (4, 7)
SPLITS = ('train', 'val', 'test', 'ood_param', 'ood_pair', 'ood_depth')


class InvalidApplication(ValueError):
    """The rule is undefined on this grid (e.g. nothing is selected)."""


def value(vec, name):
    return CONCEPTS[INDEX[name]][1][vec[INDEX[name]]]


def is_valid(vec):
    vec = tuple(vec)
    if len(vec) != len(CONCEPTS) or any(not 0 <= v < len(vals) for v, (_, vals) in zip(vec, CONCEPTS)):
        return False
    sel, sc, act, tc, d, k, _ = vec
    return (sel != 0 and act != 0 and (sel == 4) == (sc != 0) and (act == 3) == (tc != 0)
            and (act == 4) == (d != 0) == (k != 0) and not (sel == 4 and act == 3 and sc == tc))


def all_vectors():
    for (sel, sc), (act, t, d, k), g in itertools.product(SELECTOR_OPTIONS, ACTION_OPTIONS, range(8)):
        vec = (sel, sc, act, t, d, k, g)
        if is_valid(vec):
            yield vec


# ---------------------------------------------------------------- execution

def objects(x):
    labels, n = ndimage.label(x != 0)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    colors = np.zeros(n + 1, dtype=np.int64)
    colors[labels.ravel()] = x.ravel()
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return labels, n, sizes, colors, set(int(i) for i in edge) - {0}


def selection(info, sel, sc):
    _, n, sizes, colors, border = info
    if n == 0:
        return []
    ids = range(1, n + 1)
    if sel == 1:
        return [i for i in ids if sizes[i] == sizes[1:].max()]
    if sel == 2:
        return [i for i in ids if sizes[i] == sizes[1:].min()]
    if sel == 3:
        return [i for i in ids if i in border]
    return [i for i in ids if colors[i] == sc]


def _shift(a, d, k):
    y = np.zeros_like(a)
    if d == 1: y[:, :-k] = a[:, k:]
    if d == 2: y[:, k:] = a[:, :-k]
    if d == 3: y[:-k, :] = a[k:, :]
    if d == 4: y[k:, :] = a[:-k, :]
    return y


def object_step(x, info, chosen, act, t, d, k):
    labels = info[0]
    mask = np.isin(labels, chosen)
    if act == 1:
        y = x.copy(); y[mask] = 0
    elif act == 2:
        y = np.where(mask, x, 0)
    elif act == 3:
        y = x.copy(); y[mask] = t
    elif act == 4:
        moved = _shift(np.where(mask, x, 0), d, k)
        y = x.copy(); y[mask] = 0
        y[moved != 0] = moved[moved != 0]
    elif act == 5:
        p = np.pad(mask, 1)
        inner = mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        y = x.copy(); y[inner] = 0
    elif act == 6:
        y = x.copy()
        for i in chosen:
            rr, cc = np.nonzero(labels == i)
            box = y[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
            box[box == 0] = info[3][i]
    elif act == 7:
        rr, cc = np.nonzero(mask)
        y = x[rr.min():rr.max() + 1, cc.min():cc.max() + 1].copy()
    else:
        raise InvalidApplication(f'unknown action {act}')
    return y


def transform(y, g):
    if g == 0:
        return y
    if g <= 3:
        return np.rot90(y, -g)
    return (np.fliplr, np.flipud, np.transpose, lambda z: np.fliplr(np.flipud(z)).T)[g - 4](y)


def apply_concepts(grid, vec):
    vec = tuple(int(v) for v in vec)
    if not is_valid(vec):
        raise InvalidApplication(f'invalid concept vector {vec}')
    x = np.asarray(grid, dtype=np.int64)
    info = objects(x)
    chosen = selection(info, vec[0], vec[1])
    if not chosen:
        raise InvalidApplication('empty selection')
    return np.ascontiguousarray(transform(object_step(x, info, chosen, *vec[2:6]), vec[6]))


def _same(a, b):
    return a.shape == b.shape and np.array_equal(a, b)


def candidates(pairs):
    """All valid vectors consistent with every (input, output) pair."""
    xs = [np.asarray(x, dtype=np.int64) for x, _ in pairs]
    ys = [np.asarray(y, dtype=np.int64) for _, y in pairs]
    infos = [objects(x) for x in xs]
    found = []
    for sel, sc in SELECTOR_OPTIONS:
        chosen = [selection(info, sel, sc) for info in infos]
        if any(not c for c in chosen):
            continue
        for act, t, d, k in ACTION_OPTIONS:
            if sel == 4 and act == 3 and sc == t:
                continue
            first = object_step(xs[0], infos[0], chosen[0], act, t, d, k)
            gts = [g for g in range(8) if _same(transform(first, g), ys[0])]
            if not gts:
                continue
            rest = [object_step(x, info, ch, act, t, d, k) for x, info, ch in zip(xs[1:], infos[1:], chosen[1:])]
            found += [(sel, sc, act, t, d, k, g) for g in gts
                      if all(_same(transform(o, g), y) for o, y in zip(rest, ys[1:]))]
    return found


# ---------------------------------------------------------------- language

SELECTOR_PHRASES = {1: 'the largest object', 2: 'the smallest object', 3: 'every object touching the grid border'}
TRANSFORM_PHRASES = {1: 'rotate the grid 90 degrees clockwise', 2: 'rotate the grid 180 degrees clockwise',
                     3: 'rotate the grid 270 degrees clockwise', 4: 'reflect the grid across the vertical axis',
                     5: 'reflect the grid across the horizontal axis',
                     6: 'reflect the grid across the main diagonal axis',
                     7: 'reflect the grid across the anti diagonal axis'}


def selector_phrase(vec):
    return f'every object of color {vec[1]}' if vec[0] == 4 else SELECTOR_PHRASES[vec[0]]


def object_phrase(vec):
    s, act = selector_phrase(vec), vec[2]
    if act == 1:
        return f'delete {s}'
    if act == 2:
        return f'keep only {s} and delete everything else'
    if act == 3:
        return f'recolor {s} to color {vec[3]}'
    if act == 4:
        k = value(vec, 'move_amount')
        return f"move {s} {k} {'cell' if k == '1' else 'cells'} {value(vec, 'move_direction')}, leaving black behind"
    if act == 5:
        return f'hollow out {s}, keeping only the outline'
    if act == 6:
        return f'fill the bounding box of {s} with the object color'
    return f'crop the grid to the bounding box of {s}'


def step_phrases(vec):
    return [object_phrase(vec)] + ([TRANSFORM_PHRASES[vec[6]]] if vec[6] else [])


def descriptions(vec):
    steps = step_phrases(vec)
    first = ', then '.join(steps)
    return [first[0].upper() + first[1:] + '.', 'Apply in order: ' + '; '.join(steps) + '.']


_LOOKUP = {}


def parse_description(text):
    """Exact inverse of the first description template; None when not an exact template."""
    if not _LOOKUP:
        _LOOKUP.update({normalize(descriptions(v)[0]): v for v in all_vectors()})
    return _LOOKUP.get(normalize(text or ''))


def describe_instructions():
    return ['An object is a group of nonzero cells of one color connected horizontally or vertically '
            '(different objects never touch).',
            'The hidden rule is exactly one object step, optionally followed by one whole-grid transform.',
            '', 'Selectors (use exactly one):',
            '- the largest object', '- the smallest object', '- every object touching the grid border',
            '- every object of color C   (C is a digit 1-9)',
            '', 'Object steps (replace {selector} with one selector; T is a digit 1-9; K is 1, 2 or 3; '
                'DIR is left, right, up or down; write "1 cell" when K is 1 and "K cells" otherwise):',
            '- delete {selector}', '- keep only {selector} and delete everything else',
            '- recolor {selector} to color T', '- move {selector} K cells DIR, leaving black behind',
            '- hollow out {selector}, keeping only the outline',
            '- fill the bounding box of {selector} with the object color',
            '- crop the grid to the bounding box of {selector}',
            '', 'Whole-grid transforms (optional, at most one, applied after the object step):']\
        + [f'- {p}' for p in TRANSFORM_PHRASES.values()]


def answer_format():
    return ['End your reply with exactly one line of the form', 'ANSWER: <Object step>.', 'or',
            'ANSWER: <Object step>, then <whole-grid transform>.',
            'with the first letter capitalized and a final period.']


# ---------------------------------------------------------------- generation

def random_shape(rng, kind=None):
    kind = kind or rng.choice(('rect', 'blob'))
    if kind == 'big_rect':
        return np.ones((rng.randint(3, 5), rng.randint(3, 5)), bool)
    if kind == 'rect':
        return np.ones((rng.randint(1, 4), rng.randint(1, 4)), bool)
    cells = {(0, 0)}
    for _ in range(rng.randint(2, 8)):
        r, c = rng.choice(sorted(cells))
        dr, dc = rng.choice(((0, 1), (1, 0), (0, -1), (-1, 0)))
        cells.add((r + dr, c + dc))
    rs, cs = [r for r, _ in cells], [c for _, c in cells]
    shape = np.zeros((max(rs) - min(rs) + 1, max(cs) - min(cs) + 1), bool)
    for r, c in cells:
        shape[r - min(rs), c - min(cs)] = True
    return shape


def random_grid(vec, rng):
    sel, sc, act = vec[0], vec[1], vec[2]
    h, w = rng.randint(*GRID_SIZE), rng.randint(*GRID_SIZE)
    occupied = np.zeros((h, w), bool)
    placed, want = [], rng.randint(*OBJECTS)
    for _ in range(300):
        if len(placed) == want:
            break
        kind = ('big_rect' if act == 5 else 'blob' if act == 6 else None) if not placed else None
        shape = random_shape(rng, kind)
        sh, sw = shape.shape
        if sh > h or sw > w:
            continue
        if rng.random() < .3:
            side = rng.randrange(4)
            r = 0 if side == 0 else h - sh if side == 1 else rng.randint(0, h - sh)
            c = 0 if side == 2 else w - sw if side == 3 else rng.randint(0, w - sw)
        else:
            r, c = rng.randint(0, h - sh), rng.randint(0, w - sw)
        full = np.zeros((h, w), bool)
        full[r:r + sh, c:c + sw] = shape
        if (ndimage.binary_dilation(full, structure=np.ones((3, 3), bool)) & occupied).any():
            continue
        occupied |= full
        placed.append([full, rng.randint(1, 9)])
    if sel == 4 and placed:
        if all(color != sc for _, color in placed):
            placed[rng.randrange(len(placed))][1] = sc
        same = [i for i, (_, color) in enumerate(placed) if color == sc]
        if len(placed) > 1 and len(same) == len(placed):
            placed[same[-1]][1] = rng.choice([c for c in range(1, 10) if c != sc])
    grid = np.zeros((h, w), np.int64)
    for mask, color in placed:
        grid[mask] = color
    return grid


def unique_extreme(grid, sel):
    _, n, sizes, _, _ = objects(grid)
    if n < 2:
        return False
    target = sizes[1:].max() if sel == 1 else sizes[1:].min()
    return int((sizes[1:] == target).sum()) == 1


def make_task(vec, rng, attempts=400):
    """Five pairs whose four demonstrations identify exactly ``vec``."""
    vec = tuple(vec)
    for _ in range(attempts):
        grids = [random_grid(vec, rng) for _ in range(5)]
        if vec[0] in (1, 2) and not all(unique_extreme(g, vec[0]) for g in grids):
            continue
        try:
            pairs = [(g, apply_concepts(g, vec)) for g in grids]
        except InvalidApplication:
            continue
        if any(_same(x, y) for x, y in pairs):
            continue
        if candidates(pairs[:4]) == [vec]:
            return [{'input': x.tolist(), 'output': y.tolist()} for x, y in pairs]
    raise RuntimeError(f'no identifiable task for {vec} after {attempts} attempts')


def families(vec):
    fams = [f"select_{value(vec, 'selector')}", value(vec, 'action')]
    if vec[6]:
        fams.append('rotate' if vec[6] <= 3 else 'reflect')
    return fams


operations = families


def family_pairs(vec):
    return {frozenset(p) for p in itertools.combinations(families(vec), 2)}


def held_parameter(vec):
    move = (value(vec, 'move_direction'), value(vec, 'move_amount')) in HELD_MOVES
    return move or (vec[0] == 4 and vec[2] == 3 and vec[3] == vec[1] % 9 + 1)


def held_triples(limit=8):
    """Deterministic triples to hold out, each keeping all three of its pairs covered by seen rules.

    Selector-action pairs are always covered by rules without a transform; pairs with a transform
    family must stay covered by some other (non-held) triple.
    """
    triples = sorted({tuple(families(v)) for v in all_vectors()
                      if len(families(v)) == 3 and not family_pairs(v) & HELD_PAIRS})
    pairs = lambda t: {frozenset(p) for p in itertools.combinations(t, 2)}
    held = []
    for t in triples[::3] + triples[1::3] + triples[2::3]:
        if len(held) == limit:
            break
        rest = [u for u in triples if u != t and u not in held]
        covered = set().union(*(pairs(u) for u in rest))
        if all(p in covered for p in pairs(t) if p & {'rotate', 'reflect'}):
            held.append(t)
    return set(held)


def vector_groups():
    """Each vector has at most one kind of novelty; vectors with several are dropped."""
    held = held_triples()
    groups = {'seen': [], 'ood_param': [], 'ood_pair': [], 'ood_depth': []}
    for v in all_vectors():
        flags = {'ood_param': held_parameter(v), 'ood_pair': bool(family_pairs(v) & HELD_PAIRS),
                 'ood_depth': tuple(families(v)) in held}
        active = [k for k, on in flags.items() if on]
        if not active:
            groups['seen'].append(v)
        elif len(active) == 1:
            groups[active[0]].append(v)
    return groups


def _job(job):
    vec, seed = job
    try:
        return make_task(vec, random.Random(seed))
    except RuntimeError:
        return None


def generate(out, seed=0, train_per_vector=2, counts=None, workers=1):
    counts = {'val': 300, 'test': 300, 'ood_param': 100, 'ood_pair': 150, 'ood_depth': 150, **(counts or {})}
    rng = random.Random(seed)
    groups = vector_groups()
    plan = [(v, 'train') for v in groups['seen'] for _ in range(train_per_vector)]
    for split in ('val', 'test'):
        plan += [(v, split) for v in rng.sample(groups['seen'], counts[split])]
    for split in ('ood_param', 'ood_pair', 'ood_depth'):
        pool, n = groups[split], counts[split]
        plan += [(v, split) for v in (rng.sample(pool, n) if n <= len(pool) else rng.choices(pool, k=n))]
    jobs = [(v, rng.getrandbits(64)) for v, _ in plan]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            tasks = pool.map(_job, jobs, chunksize=4)
    else:
        tasks = [_job(j) for j in jobs]
    visual, annotations, skipped = [], [], Counter()
    for (vec, split), pairs in zip(plan, tasks):
        if pairs is None:
            skipped[split] += 1
            continue
        tid = f'O{rng.getrandbits(80):020x}'
        visual.append({'task_id': tid, 'split': split, 'train': pairs[:4], 'test': pairs[4:]})
        annotations.append({'task_id': tid, 'concept_vector': list(vec), 'concepts': dict(zip(NAMES, vec)),
                            'active_operations': families(vec), 'descriptions': descriptions(vec),
                            'source': 'object_concept_exact_generator'})
    rng.shuffle(visual)
    split_counts = {s: sum(r['split'] == s for r in visual) for s in SPLITS}
    out = Path(out)
    write_json(out / 'visual.json', visual)
    write_json(out / 'annotations.json', annotations)
    write_json(out / 'provenance.json', {
        'seed': seed, 'schema': 'arc_latent.prepare_object_concepts', 'grid_height_width_range': list(GRID_SIZE),
        'objects_per_grid': list(OBJECTS),
        'concepts': [{'slot': i, 'name': n, 'values': dict(enumerate(vals))} for i, (n, vals) in enumerate(CONCEPTS)],
        'zero_means': 'concept not applied', 'constraints': list(CONSTRAINTS),
        'valid_vectors': sum(1 for _ in all_vectors()), 'vectors_per_group': {k: len(v) for k, v in groups.items()},
        'held_moves': sorted(map(list, HELD_MOVES)), 'held_pairs': sorted('+'.join(sorted(p)) for p in HELD_PAIRS),
        'held_triples': sorted('+'.join(t) for t in held_triples()),
        'identifiability': 'the 4 demonstrations of every task are consistent with exactly one valid vector',
        'tasks_per_split': split_counts, 'skipped_unidentifiable': dict(skipped), 'human_descriptions': False})
    print({'tasks': len(visual), 'splits': split_counts, 'skipped': dict(skipped)})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/synthetic_objects_v1')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--train-per-vector', type=int, default=2)
    p.add_argument('--val', type=int, default=300)
    p.add_argument('--test', type=int, default=300)
    p.add_argument('--ood-param', type=int, default=100)
    p.add_argument('--ood-pair', type=int, default=150)
    p.add_argument('--ood-depth', type=int, default=150)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    generate(a.out, a.seed, a.train_per_vector,
             {'val': a.val, 'test': a.test, 'ood_param': a.ood_param, 'ood_pair': a.ood_pair,
              'ood_depth': a.ood_depth}, a.workers)

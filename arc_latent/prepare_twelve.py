"""Independent 10x10/12-rule dataset; preserves the original six-rule generator."""
import argparse
import random
from pathlib import Path
from .prepare import transform as six_transform, TEXTS, ATTRS
from .data import write_json

NAMES = ['左右镜像', '上下镜像', '顺时针90度旋转', '180度旋转', '右移一格', '非黑格改红',
         '逆时针90度旋转', '主对角线镜像', '副对角线镜像', '左移一格', '上移一格', '下移一格']
EXTRA_TEXTS = [
 ['Rotate the whole grid 90 degrees counterclockwise.', 'Turn the entire grid a quarter turn to the left.'],
 ['Reflect the whole grid across the main diagonal from top left to bottom right.', 'Transpose the grid, exchanging row and column coordinates.'],
 ['Reflect the whole grid across the anti-diagonal from top right to bottom left.', 'Mirror all cells across the diagonal joining the upper right and lower left corners.'],
 ['Shift the whole grid one cell left, filling empty cells with black and discarding cells past the edge.', 'Move all contents left by one column without wrapping.'],
 ['Shift the whole grid one cell up, filling empty cells with black and discarding cells past the edge.', 'Move all contents up by one row without wrapping.'],
 ['Shift the whole grid one cell down, filling empty cells with black and discarding cells past the edge.', 'Move all contents down by one row without wrapping.'],
]
RULE_ATTRS = list(ATTRS)
RULE_ATTRS[4] = ('translation', 'right', 'unchanged')
RULE_ATTRS += [('rotation270', 'none', 'unchanged'), ('reflection', 'main_diagonal', 'unchanged'),
               ('reflection', 'anti_diagonal', 'unchanged'), ('translation', 'left', 'unchanged'),
               ('translation', 'up', 'unchanged'), ('translation', 'down', 'unchanged')]


def transform(x, op):
    if not x or any(len(row) != len(x) for row in x):
        raise ValueError('Require square grid')
    if 0 <= op < 6:
        return six_transform(x, op)
    if op == 6:
        return [list(row) for row in zip(*x)][::-1]
    if op == 7:
        return [list(row) for row in zip(*x)]
    if op == 8:
        return [list(row)[::-1] for row in zip(*x)][::-1]
    if op == 9:
        return [row[1:] + [0] for row in x]
    if op == 10:
        return [row[:] for row in x[1:]] + [[0]*len(x)]
    if op == 11:
        return [[0]*len(x)] + [row[:] for row in x[:-1]]
    raise ValueError(op)


def generate(out, n=20, side=10, seed=0):
    if n < 10 or side < 4:
        raise ValueError('Use n>=10 and side>=4')
    out = Path(out)
    if any((out/f).exists() for f in ['visual.json', 'annotations.json']):
        raise FileExistsError('Use a fresh output directory to preserve datasets')
    rng = random.Random(seed)
    visual, annotations, seen = [], [], set()
    for op in range(12):
        for ci, color in enumerate([1,3,4,5]):
            for j in range(n):
                split = 'ood' if ci == op % 4 else 'train' if j < int(.7*n) else 'val' if j < int(.85*n) else 'test'
                pairs = []
                for _ in range(5):
                    for attempt in range(10000):
                        x = [[color if rng.random()<.35 else 0 for _ in range(side)] for _ in range(side)]
                        key = tuple(map(tuple, x))
                        ys = [transform(x, rule) for rule in range(12)]
                        if key not in seen and len({tuple(map(tuple, y)) for y in ys})==12:
                            seen.add(key)
                            break
                    else:
                        raise RuntimeError('Failed to generate unambiguous sample')
                    pairs.append({'input': x, 'output': ys[op]})
                tid = f't{rng.getrandbits(64):016x}'
                operation, axis, change = RULE_ATTRS[op]
                visual.append({'task_id':tid, 'split':split, 'train':pairs[:4], 'test':pairs[4:]})
                annotations.append({'task_id':tid, 'concept_id':str(op), 'descriptions':(TEXTS+EXTRA_TEXTS)[op],
                                    'source':'synthetic_template_not_human', 'input_color':color,
                                    'attributes':{'operation':operation, 'axis':axis, 'selection':'all_cells', 'color_change':change}})
    rng.shuffle(visual)
    assert len({r['task_id'] for r in visual})==len(visual)
    write_json(out/'visual.json', visual)
    write_json(out/'annotations.json', annotations)
    write_json(out/'provenance.json', {'seed':seed, 'side':side, 'rules':NAMES, 'tasks':len(visual),
               'n_per_rule_color':n, 'split_counts':{s:sum(r['split']==s for r in visual) for s in ['train','val','test','ood']},
               'held_out_combination':'color_index == rule_index % 4', 'all_inputs_unique':True,
               'all_twelve_outputs_distinct_per_input':True, 'axis_field':'reflection axis OR translation direction',
               'scope':'Known rules, new realizations; OOD is unseen rule-color combinations, not unseen rules.'})
    print('Generated', len(visual), 'tasks', side, 'x', side, flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='data/synthetic_10x10_12rules')
    p.add_argument('--n',type=int,default=20)
    p.add_argument('--side',type=int,default=10)
    p.add_argument('--seed',type=int,default=0)
    a=p.parse_args()
    generate(a.out,a.n,a.side,a.seed)

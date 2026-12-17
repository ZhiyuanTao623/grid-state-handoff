"""Concept schemas used by the stepwise executor: how a concept vector is encoded, split into primitives and run.

- ``V1Schema``: composable grid concepts (``prepare_concept_synthetic``); primitives are the seven operation
  families applied in slot order; 14x14 canvas.
- ``V2Schema``: object concepts (``prepare_object_concepts``); a rule is one object step (selector + action)
  optionally followed by one whole-grid transform, so it has one or two primitives; 22x22 canvas.
"""
import numpy as np
import torch
from torch.nn import functional as F


class _Schema:
    slot_sizes = ()

    @property
    def formal_dim(self):
        return sum(self.slot_sizes)

    def onehot(self, vectors):
        v = torch.as_tensor(vectors, dtype=torch.long)
        if v.dim() == 1:
            v = v[None]
        return torch.cat([F.one_hot(v[:, s], n) for s, n in enumerate(self.slot_sizes)], 1).float()

    def seen_pairs(self):
        return set().union(*(self.family_pairs(v) for v in self.vector_groups()['seen']))


class V1Schema(_Schema):
    name = 'v1'
    side = 14
    op_slots = {'rotate': (0,), 'reflect': (1,), 'translate': (2, 3), 'recolor_exact': (4, 5),
                'recolor_nonzero': (6,), 'mask': (7,), 'crop': (8,)}
    families = tuple(op_slots)

    def __init__(self):
        from . import prepare_concept_synthetic as program
        self.program = program
        self.slot_sizes = tuple(len(values) for _, values in program.CONCEPTS)

    def operations(self, vec):
        return self.program.operations(tuple(int(v) for v in vec))

    def decompose(self, vec):
        vec = tuple(int(v) for v in vec)
        steps = []
        for op in self.operations(vec):
            step = [0] * len(vec)
            for s in self.op_slots[op]:
                step[s] = vec[s]
            steps.append(tuple(step))
        return steps

    def apply_step(self, grid, step):
        return self.program.apply_concepts(grid, step)

    def family_index(self, step):
        ops = self.operations(step)
        return self.families.index(ops[0]) if ops else 0

    def step_label(self, step):
        op = self.operations(step)[0]
        return f"{op}({','.join(self.program.CONCEPTS[s][1][step[s]] for s in self.op_slots[op])})"

    def family_pairs(self, vec):
        return self.program.family_pairs(vec)

    def vector_groups(self):
        return self.program.vector_groups()


class V2Schema(_Schema):
    name = 'v2'
    side = 22
    families = ('object_step', 'grid_transform')

    def __init__(self):
        from . import prepare_object_concepts as program
        self.program = program
        self.slot_sizes = tuple(len(values) for _, values in program.CONCEPTS)

    @staticmethod
    def is_transform_step(step):
        return step[0] == 0 and step[6] != 0

    def operations(self, vec):
        vec = tuple(int(v) for v in vec)
        if self.is_transform_step(vec):
            return ['rotate' if vec[6] <= 3 else 'reflect']
        return self.program.families(vec) if vec[0] and vec[2] else []

    def decompose(self, vec):
        vec = tuple(int(v) for v in vec)
        steps = [vec[:6] + (0,)] if vec[0] or vec[2] else []
        if vec[6]:
            steps.append((0, 0, 0, 0, 0, 0, vec[6]))
        return steps

    def apply_step(self, grid, step):
        if self.is_transform_step(step):
            return np.ascontiguousarray(self.program.transform(np.asarray(grid, dtype=np.int64), step[6]))
        return self.program.apply_concepts(grid, step)

    def family_index(self, step):
        return 1 if self.is_transform_step(step) else 0

    def step_label(self, step):
        p = self.program
        if self.is_transform_step(step):
            return p.TRANSFORMS[step[6] - 1]
        selector = f'color{step[1]}' if step[0] == 4 else p.value(step, 'selector')
        action = p.value(step, 'action')
        extra = {3: f',to{step[3]}', 4: f",{p.value(step, 'move_direction')}{step[5]}"}.get(step[2], '')
        return f'{action}({selector}{extra})'

    def family_pairs(self, vec):
        return self.program.family_pairs(vec)

    def vector_groups(self):
        return self.program.vector_groups()


SCHEMAS = {'v1': V1Schema, 'v2': V2Schema}


def get_schema(name):
    return SCHEMAS[name]()

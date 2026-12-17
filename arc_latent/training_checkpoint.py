"""Crash-safe checkpoints for deterministic training resumption."""

from pathlib import Path

import torch


def save_resume(path, *, step, model, optimizer, best, history, rng, identity, scheduler=None):
    """Atomically save all mutable state needed to continue after ``step``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        'version': 1,
        'identity': identity,
        'step': step,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'best': best,
        'history': history,
        'sampler_rng': rng.getstate(),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def load_resume(path, *, model, optimizer, rng, identity, scheduler=None):
    """Restore a checkpoint and return ``(step, best, history)``."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('version') != 1:
        raise ValueError(f'unsupported resume checkpoint version in {path}')
    if state.get('identity') != identity:
        raise ValueError(f'resume checkpoint configuration does not match this run: {path}')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None:
        if state['scheduler'] is None:
            raise ValueError(f'resume checkpoint has no scheduler state: {path}')
        scheduler.load_state_dict(state['scheduler'])
    rng.setstate(state['sampler_rng'])
    torch.set_rng_state(state['torch_rng'])
    if torch.cuda.is_available() and state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step'], state['best'], state['history']

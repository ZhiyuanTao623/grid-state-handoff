import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arc_latent.concept_rule_token import onehot_slots
from arc_latent.own_rule_token import RuleTokenExecutor
from arc_latent.prepare_concept_synthetic import (EmptyCropError, all_vectors, apply_concepts, held_parameter,
                                                  is_valid, operations, random_grid, vector_groups)
from arc_latent.stepwise_executor import (FAMILIES, OP_SLOTS, aggregate_diagnostics, apply_step, decompose,
                                          evaluate, execute_soft, family_index, intermediate_grids,
                                          program_in_order, run_chain)

DEVICE = torch.device('cpu')


def tiny(n=1):
    torch.manual_seed(0)
    return nn.ModuleList([RuleTokenExecutor(side=6, formal_dim=38, dim=32, layers=1) for _ in range(n)]).eval()


def test_decompose_keeps_one_valid_primitive_per_step():
    for vec in list(all_vectors())[::37]:
        steps = decompose(vec)
        assert len(steps) == len(operations(vec))
        for step, op in zip(steps, operations(vec)):
            assert is_valid(step) and operations(step) == [op]
            assert all(step[s] == vec[s] for s in OP_SLOTS[op])
            assert FAMILIES[family_index(step)] == op


def test_stepwise_program_equals_full_program():
    rng = random.Random(0)
    checked = 0
    for vec in rng.sample(list(all_vectors()), 1000):
        if not operations(vec):
            continue
        grid = random_grid(vec, rng)
        try:
            full = apply_concepts(grid, vec)
        except EmptyCropError:
            continue
        assert np.array_equal(intermediate_grids(grid, vec)[-1], full)
        assert np.array_equal(program_in_order(grid, decompose(vec)), full)
        checked += 1
    assert checked > 900


def test_shared_chain_matches_direct_execution():
    executors = tiny()
    model = executors[0]
    x = torch.randint(0, 11, (3, 6, 6))
    steps = [(1, 0, 0, 0, 0, 0, 0, 0, 0)] * 3
    with torch.no_grad():
        hard = model.execute(x, model.rule_token(onehot_slots(steps)))
        soft = execute_soft(model, F.one_hot(x, 11).permute(0, 3, 1, 2).float(), model.rule_token(onehot_slots(steps)))
        assert torch.allclose(hard, soft, atol=1e-5)
        assert torch.allclose(run_chain(executors, x, [[s] for s in steps], 'hard', DEVICE), hard)
        assert torch.allclose(run_chain(executors, x, [[s] for s in steps], 'soft', DEVICE), hard, atol=1e-5)


def test_separate_executors_route_each_sample_to_its_family():
    executors = tiny(len(FAMILIES))
    x = torch.randint(0, 11, (3, 6, 6))
    steps = [(1, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0, 0, 1), (0, 2, 0, 0, 0, 0, 0, 0, 0)]
    with torch.no_grad():
        routed = apply_step(executors, x, steps, 'hard', DEVICE)
        for i, step in enumerate(steps):
            model = executors[family_index(step)]
            alone = model.execute(x[i:i + 1], model.rule_token(onehot_slots([step])))
            assert torch.allclose(routed[i:i + 1], alone, atol=1e-5)


def test_program_order_detects_commutative_and_noncommutative_pairs():
    grid = np.zeros((6, 7), dtype=int)
    grid[1, 2], grid[4, 5] = 3, 4
    rotate, recolor = (1, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 2, 0, 0)
    translate = (0, 0, 2, 1, 0, 0, 0, 0, 0)
    assert np.array_equal(program_in_order(grid, [rotate, recolor]), program_in_order(grid, [recolor, rotate]))
    assert not np.array_equal(program_in_order(grid, [rotate, translate]), program_in_order(grid, [translate, rotate]))


def test_evaluate_handles_zero_step_predictions():
    executors = tiny()
    x = torch.randint(0, 10, (6, 6))
    items = {'same': {'x': x, 'vector': (0,) * 9, 'steps': [], 'gold': x},
             'other': {'x': x, 'vector': (0,) * 9, 'steps': [], 'gold': (x + 1) % 10}}
    correct, _, _ = evaluate(executors, items, DEVICE, 'hard')
    assert correct == {'same': True, 'other': False}


def test_aggregate_diagnostics_counts():
    transitions = [{'tid': 't', 'family': 'rotate', 'step': 0, 'A_ok': True, 'B_ok': True},
                   {'tid': 't', 'family': 'translate', 'step': 1, 'A_ok': True, 'B_ok': False},
                   {'tid': 'u', 'family': 'rotate', 'step': 0, 'A_ok': False, 'B_ok': True}]
    tasks = [{'tid': 't', 'signature': 'rotate+translate', 'steps': 2, 'A_full': False, 'B_full': False},
             {'tid': 'u', 'signature': 'rotate', 'steps': 1, 'A_full': False, 'B_full': True}]
    out = aggregate_diagnostics(transitions, tasks)
    assert sum(v['transitions'] for v in out['by_family'].values()) == len(transitions)
    pair = out['by_signature']['rotate+translate']
    assert pair['A_all_primitives_correct'] == 1 and pair['A_all_primitives_correct_but_full_wrong'] == 1
    assert pair['B_step1_correct'] == 1 and pair['B_step2_correct'] == 0


def test_recurrent_whole_repeats_the_full_vector_per_primitive():
    from arc_latent.stepwise_executor import as_recurrent_whole
    vec = (1, 0, 2, 1, 0, 0, 0, 0, 1)
    data = {'t': {'vector': vec, 'steps': decompose(vec)}}
    assert as_recurrent_whole(data)['t']['steps'] == [vec] * 3


def test_sequence_executor_matches_single_token_execution_and_is_order_sensitive():
    from arc_latent.stepwise_executor import SequenceTokenExecutor, sequence_logits
    torch.manual_seed(0)
    model = SequenceTokenExecutor(side=6, formal_dim=38, dim=32, layers=1).eval()
    x = torch.randint(0, 11, (2, 6, 6))
    a, b = (1, 0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 2, 1, 0, 0, 0, 0, 0)
    with torch.no_grad():
        model.step_embed.zero_()
        single = model.execute(x, model.rule_token(onehot_slots([a, a])))
        assert torch.allclose(sequence_logits(model, x, [[a], [a]], DEVICE), single, atol=1e-5)
        model.step_embed.normal_()
        ab = sequence_logits(model, x, [[a, b], [a, b]], DEVICE)
        ba = sequence_logits(model, x, [[b, a], [b, a]], DEVICE)
        assert not torch.allclose(ab, ba)


def test_load_executors_restores_sequence_class(tmp_path):
    from arc_latent.stepwise_executor import SequenceTokenExecutor, load_executors
    model = SequenceTokenExecutor(side=6, formal_dim=38, dim=32, layers=1)
    torch.save({'models': [model.state_dict()], 'config': model.config, 'executor_class': 'SequenceTokenExecutor'},
               tmp_path / 'executor.pt')
    loaded = load_executors(tmp_path / 'executor.pt', DEVICE)
    assert isinstance(loaded[0], SequenceTokenExecutor)
    assert torch.equal(loaded[0].step_embed, model.step_embed)


def test_segmented_latent_executor_aligns_tokens_without_grid_feedback(tmp_path):
    from arc_latent.stepwise_executor import (SegmentedLatentExecutor, load_executors,
                                              segmented_logits)
    torch.manual_seed(0)
    model = SegmentedLatentExecutor(side=6, formal_dim=38, dim=32, layers=1).eval()
    x = torch.randint(0, 11, (2, 6, 6))
    a = (1, 0, 0, 0, 0, 0, 0, 0, 0)
    b = (0, 0, 2, 1, 0, 0, 0, 0, 0)
    with torch.no_grad():
        one = segmented_logits(model, x, [[a], [a]], DEVICE)
        direct = model.execute(x, model.rule_token(onehot_slots([a, a])))
        assert torch.allclose(one, direct, atol=1e-5)
        assert not torch.allclose(segmented_logits(model, x, [[a, b], [a, b]], DEVICE),
                                  segmented_logits(model, x, [[b, a], [b, a]], DEVICE))
    torch.save({'models': [model.state_dict()], 'config': model.config,
                'executor_class': 'SegmentedLatentExecutor'}, tmp_path / 'executor.pt')
    loaded = load_executors(tmp_path / 'executor.pt', DEVICE)
    assert isinstance(loaded[0], SegmentedLatentExecutor)


def test_segmented_latent_aux_readout_does_not_change_inference_path():
    from arc_latent.stepwise_executor import SegmentedLatentExecutor

    torch.manual_seed(7)
    model = SegmentedLatentExecutor(side=6, formal_dim=38, dim=32, layers=1).eval()
    x = torch.randint(0, 10, (2, 6, 6), device=DEVICE)
    tokens = torch.randn(2, 2, 32, device=DEVICE)
    model = model.to(DEVICE)
    with torch.no_grad():
        ordinary = model.execute_segmented(x, tokens)
        final, intermediate = model.execute_segmented_with_intermediates(x, tokens)
    assert torch.equal(ordinary, final)
    assert len(intermediate) == 1
    assert intermediate[0].shape == ordinary.shape


def test_segmented_boundary_controls_preserve_one_step_semantics_and_checkpoint_class(tmp_path):
    from arc_latent.stepwise_executor import (SegmentedLinearNormExecutor, SegmentedLinearReembedExecutor,
                                              SegmentedResetExecutor, SegmentedSigmoidL1Executor,
                                              SegmentedSoftmaxT2Executor, load_executors, segmented_logits)
    x = torch.randint(0, 11, (2, 6, 6))
    a = (1, 0, 0, 0, 0, 0, 0, 0, 0)
    b = (0, 0, 2, 1, 0, 0, 0, 0, 0)
    for executor_class in (SegmentedResetExecutor, SegmentedLinearReembedExecutor,
                           SegmentedLinearNormExecutor, SegmentedSigmoidL1Executor,
                           SegmentedSoftmaxT2Executor):
        torch.manual_seed(0)
        model = executor_class(side=6, formal_dim=38, dim=32, layers=1).eval()
        with torch.no_grad():
            one = segmented_logits(model, x, [[a], [a]], DEVICE)
            direct = model.execute(x, model.rule_token(onehot_slots([a, a])))
            assert torch.allclose(one, direct, atol=1e-5)
            assert not torch.allclose(segmented_logits(model, x, [[a, b], [a, b]], DEVICE),
                                      segmented_logits(model, x, [[b, a], [b, a]], DEVICE))
        path = tmp_path / f'{executor_class.__name__}.pt'
        torch.save({'models': [model.state_dict()], 'config': model.config,
                    'executor_class': executor_class.__name__}, path)
        loaded = load_executors(path, DEVICE)
        assert isinstance(loaded[0], executor_class)


def test_pool_records_rates_and_composition_gap():
    from arc_latent.stepwise_executor import METRICS, pool_records
    base = {m: False for m in METRICS}
    seed0 = {'a': {**base, 'signature': 'x', 'A_local_all': True, 'B_full': True},
             'b': {**base, 'signature': 'x', 'A_local_all': True, 'A_full': True, 'B_full': True}}
    seed1 = {'a': {**base, 'signature': 'x', 'A_local_all': True}}
    out = pool_records([seed0, seed1], 'signature')['x']
    assert out['n'] == 3
    assert abs(out['A_local_all'] - 1) < 1e-9 and abs(out['A_full'] - 1 / 3) < 1e-9
    assert abs(out['composition_gap'] - 2 / 3) < 1e-9 and abs(out['B_full'] - 2 / 3) < 1e-9


def test_task_level_records_single_step_consistency():
    from arc_latent.stepwise_executor import task_level_records
    single, stepwise = tiny(), tiny()
    vec = (1, 0, 2, 1, 0, 0, 0, 0, 0)
    grid = torch.randint(0, 10, (6, 6))
    steps = decompose(vec)
    inter = [grid] + [torch.randint(0, 10, (6, 6)) for _ in steps]
    data = {'t': {'vector': vec, 'steps': steps, 'query': torch.stack(inter)}}
    rec = task_level_records(single, stepwise, data, ['t'], DEVICE)['t']
    assert rec['steps'] == 2 and rec['signature'].startswith('rotate(90)+translate(right,1)')
    with torch.no_grad():
        last = stepwise[0].execute(inter[1][None], stepwise[0].rule_token(onehot_slots([steps[1]])))
    assert rec['B_oracle_last_step'] == bool((last.argmax(1) == inter[2]).all())


def test_flops_scale_with_forwards_and_layers():
    from arc_latent.stepwise_executor import executor_parameters, flops_per_task
    assert flops_per_task(4, 2) == flops_per_task(8, 1) == 2 * flops_per_task(4, 1)
    assert executor_parameters(4) == 12911627


def test_training_primitives_never_contain_held_parameters():
    seen = vector_groups()['seen']
    primitives = {step for vec in seen for step in decompose(vec)}
    assert primitives and not any(held_parameter(p) for p in primitives)
    assert all(len(operations(p)) == 1 for p in primitives)


def test_scratchpad_step_tokens_carry_step_identity_only():
    from arc_latent.stepwise_executor import ScratchpadExecutor, step_token
    torch.manual_seed(0)
    model = ScratchpadExecutor(side=6, formal_dim=38, dim=32, layers=1).eval()
    steps = [(1, 0, 0, 0, 0, 0, 0, 0, 0), (0, 2, 0, 0, 0, 0, 0, 0, 0)]
    first = step_token(model, steps, 0, DEVICE)
    second = step_token(model, steps, 1, DEVICE)
    assert not torch.allclose(first, second)  # the step index changes the token
    plain = model.rule_token(onehot_slots(steps))
    assert torch.allclose(first, plain + model.step_embed[0], atol=1e-6)
    with torch.no_grad():
        model.step_embed.zero_()
    # With a zero step embedding the scratchpad executor is the whole-token recurrence (M1).
    assert torch.allclose(step_token(model, steps, 1, DEVICE), plain)
    assert torch.allclose(step_token(model, steps, None, DEVICE), plain)


def test_scratchpad_hard_evaluation_passes_step_index():
    from arc_latent.stepwise_executor import ScratchpadExecutor, predict
    torch.manual_seed(0)
    model = ScratchpadExecutor(side=6, formal_dim=38, dim=32, layers=1)
    with torch.no_grad():
        model.step_embed.mul_(200)  # make the step identity decisive for the prediction
    executors = nn.ModuleList([model]).eval()
    rng = random.Random(0)
    vectors = [v for v in all_vectors() if len(operations(v)) == 2][:6]
    items = {}
    for i, vec in enumerate(vectors):
        x = torch.tensor([[rng.randrange(10) for _ in range(6)] for _ in range(6)])
        items[i] = {'x': x, 'vector': vec, 'steps': [vec, vec], 'gold': x}
    preds = predict(executors, items, DEVICE, 'hard')
    for t in items:
        items[t]['gold'] = preds[t]
    correct, _, _ = evaluate(executors, items, DEVICE, 'hard')
    assert all(correct.values())


def test_untied_codebook_init_matches_grid_state_reentry_at_start():
    from arc_latent.stepwise_executor import SegmentedUntiedCodebookInitExecutor, segmented_logits
    torch.manual_seed(0)
    model = SegmentedUntiedCodebookInitExecutor(side=6, formal_dim=38, dim=32, layers=1).eval()
    vectors = [v for v in all_vectors() if len(operations(v)) == 2][:4]
    steps = [decompose(v) for v in vectors]
    x = torch.randint(0, 10, (4, 6, 6))
    with torch.no_grad():
        untied = segmented_logits(model, x, steps, DEVICE)
        tied = run_chain(nn.ModuleList([model]), x, steps, 'soft', DEVICE)
    assert torch.allclose(untied, tied, atol=1e-5)


def test_scheduled_sampling_reduces_to_latent_handoff_and_full_forcing():
    from arc_latent.stepwise_executor import SegmentedLatentExecutor, segmented_logits
    torch.manual_seed(0)
    model = SegmentedLatentExecutor(side=6, formal_dim=38, dim=32, layers=1).eval()
    vectors = [v for v in all_vectors() if len(operations(v)) == 2][:4]
    steps = [decompose(v) for v in vectors]
    x = torch.randint(0, 10, (4, 6, 6))
    mid = torch.randint(0, 10, (4, 6, 6))
    tokens = torch.stack([model.rule_token(onehot_slots([s[k] for s in steps])) for k in range(2)], 1)
    with torch.no_grad():
        assert torch.allclose(model.execute_segmented_scheduled(x, tokens, [mid], 0.),
                              segmented_logits(model, x, steps, DEVICE))
        forced = model.execute_segmented_scheduled(x, tokens, [mid], 1.)
        direct = model.execute(mid, tokens[:, 1])
    assert torch.allclose(forced, direct, atol=1e-5)

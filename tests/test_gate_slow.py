"""The call gate on Qwen/Qwen3-0.6B with calc_s4 (fp32). Run with --run-slow; a few minutes on CPU, seconds on a GPU.

It uses the cached write directions and veto (see tests/test_registry_slow.py). With the arithmetic program's scripted
prompt: the calculator fires on an arithmetic question (a true fire) and on a number question (a false fire, the sum of
the two numbers); fire-state collection labels both; a gate that passes leaves every completion as it was; a gate that
blocks leaves the plain host's completion, token for token.
"""

import os

import pytest

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/rl-gpu-run.md)
ITEMS = [("What is 582 * 193?", "112326"), ("Which is larger, 85419 or 6428?", "85419")]


@pytest.fixture(scope="module")
def setup():
    import dspy
    import torch

    from dspy_implant import ImplantBackend
    from dspy_implant.arithmetic import SCRIPTED_INSTRUCTION, metric
    from dspy_implant.rl.program import ProgramReplay

    torch.set_num_threads(min(8, torch.get_num_threads()))
    backend = ImplantBackend("Qwen/Qwen3-0.6B", implants=["calc_s4"], device=DEVICE, max_tokens=48, batch_size=2)
    program = dspy.ChainOfThought("question -> answer")
    program.predict.signature = program.predict.signature.with_instructions(SCRIPTED_INSTRUCTION)
    examples = [dspy.Example(question=q, answer=a).with_inputs("question") for q, a in ITEMS]
    prompts = [ProgramReplay(program, backend, metric, dspy.ChatAdapter()).prompt(ex) for ex in examples]
    return backend, program, examples, prompts


def test_collection_labels_a_true_and_a_false_calculator_fire(setup):
    from dspy_implant.gate import collect_fire_states

    backend, program, examples, _ = setup
    states, calls = collect_fire_states(backend, program, examples, max_tokens=48)
    by_item = {s.item: s for s in states}
    assert set(by_item) == {0, 1}, [c.completion for c in calls]
    assert by_item[0].true
    assert by_item[0].value == "112326"
    assert not by_item[1].true  # 'We compute 85419 + 6428 =' -> 91847, not the answer
    assert by_item[1].value != "85419"
    assert by_item[0].state.shape == (backend.model.config.hidden_size,)
    assert backend.gate is None


def test_a_passing_gate_changes_nothing_and_a_blocking_gate_leaves_the_plain_host(setup):
    import torch

    from dspy_implant.gate import CallGate

    backend, _, _, prompts = setup
    d = backend.model.config.hidden_size
    want = [(c.completion, c.writes) for c in backend.generate_batch(prompts)]
    assert all(w for _, w in want)
    try:
        backend.set_gate(CallGate({"calc_s4": (torch.zeros(d), 1.0)}))
        assert [(c.completion, c.writes) for c in backend.generate_batch(prompts)] == want
        backend.set_gate(CallGate({"calc_s4": (torch.zeros(d), -1.0)}))
        blocked = backend.generate_batch(prompts)
        backend.set_implants([])
        plain = backend.generate_batch(prompts)
    finally:
        backend.set_gate(None)
        backend.set_implants(["calc_s4"])
    assert [c.writes for c in blocked] == [(), ()]
    assert [c.completion for c in blocked] == [c.completion for c in plain]

"""The machine verifier on the real host, Qwen/Qwen3-0.6B (chat), in fp32. Run with --run-slow.

The first run solves write directions for the digit tokens and '.' (a few minutes on a CPU); they are cached under
$DSPY_IMPLANT_CACHE or ~/.cache/dspy-implant.
"""

import os

import pytest
from micromachines.hdl import Lin, Net, compile_net
from toy_machines import copy_machine

from dspy_implant import _writer_kernel as wk
from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")
MODEL = "Qwen/Qwen3-0.6B"

DIGITS, DIGIT_REF = copy_machine({f"D{d}": str(d) for d in range(10)}, eq="=", end=".", sep="")
FIRING = [f"{d}=" for d in range(10)] + [f"x = 4{d}=" for d in range(10)] + [f"It is {d}=" for d in range(10)]
SILENT = ["=", "7", "a=", "7 =", "It is 7", "x == y", "Total: 7 = 7", "seven=", "=7", "77"]


@pytest.fixture(scope="module")
def backend():
    from dspy_implant import ImplantBackend

    return ImplantBackend(MODEL, device=DEVICE, dtype="float32", temperature=0.0, max_tokens=8)


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


def test_a_digit_copier_passes_every_gate_on_qwen3(backend, tmp_path):
    machines = tmp_path / "work" / "machines"
    wk.MachineAPI(backend.tokenizer, machines.parent).register_machine("digit_copy", DIGITS, DIGIT_REF, FIRING + SILENT)
    del mf.SPECS["digit_copy"]
    verdict = vf.verify_on_backend(backend, machines, "digit_copy")
    print(verdict.summary())
    assert verdict.passed, verdict.summary()
    assert verdict.gate("exactness").detail == "40 cases (30 where it writes, 10 where it stays silent); all match the reference"


def opens_a_turn():
    """Writes '0' after every '<|im_start|>', which opens every chat turn. It has the digit copier's outputs, so it reuses
    the write directions already solved for them."""

    def build():
        ns = len(DIGITS["syms"])
        n1 = Net(ns)
        n2 = Net(ns + 1)
        eq = DIGITS["syms"].index("EQ")
        return compile_net(n1, [n1.relu(n1.inp(eq))]), compile_net(n2, [n2.relu(n2.inp(eq)), *[Lin()] * (len(DIGITS["out"]) - 1)])

    return {**DIGITS, "build": build, "K": 1, "W": 1, "text": {**DIGITS["text"], "EQ": "<|im_start|>"}}


def test_a_machine_that_fires_on_chat_text_fails_silence_on_qwen3(backend, tmp_path):
    machines = tmp_path / "work" / "machines"
    wk.MachineAPI(backend.tokenizer, machines.parent).register_machine("turns", opens_a_turn(), lambda context: "", ["hello"])
    del mf.SPECS["turns"]
    verdict = vf.verify_on_backend(backend, machines, "turns", limits=vf.Limits(min_firing_cases=0, min_silent_cases=1))
    print(verdict.summary())
    gate = verdict.gate("silence")
    assert verdict.gate("head").passed, verdict.summary()
    assert not gate.passed, verdict.summary()
    assert gate.examples[0].endswith("<|im_start|>': writes OD0")

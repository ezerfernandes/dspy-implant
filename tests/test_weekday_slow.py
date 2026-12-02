"""The scripted writer's weekday adder on Qwen/Qwen3-0.6B. Run with --run-slow.

The machine cell runs verbatim in the sandboxed kernel, as the scripted session sends it, and the machine it registers
passes every verification gate on the host. The first run solves write directions for the seven day tokens (minutes
on a CPU); they are cached under $DSPY_IMPLANT_CACHE or ~/.cache/dspy-implant.
"""

import os

import pytest
from test_kernel_sandbox import needs_sandbox

from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf
from dspy_implant import weekday
from dspy_implant.kernel import ImplantKernel

pytestmark = [pytest.mark.slow, needs_sandbox]
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")
MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


def test_the_weekday_adder_registers_and_verifies_on_qwen3(tmp_path):
    from dspy_implant import ImplantBackend

    backend = ImplantBackend(MODEL, device=DEVICE, dtype="float32", temperature=0.0, max_tokens=8)
    work = tmp_path / "writer" / "work"
    with ImplantKernel.for_backend(backend, work, timeout=300) as kernel:
        out = kernel.run(weekday.MACHINE)
    print(out)
    assert "cases: 179 (163 where it writes, 16 where it stays silent); the machine matches all of them" in out
    assert "test_machine('weekday_add'): 3 cases, 3 match the reference, 0 differ, 0 errors" in out
    verdict = vf.verify_on_backend(backend, work / "machines", "weekday_add")
    print(verdict.summary())
    assert verdict.passed, verdict.summary()

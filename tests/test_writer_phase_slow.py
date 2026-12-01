"""compile with allow_new_machines=True on Qwen/Qwen3-0.6B, with a scripted writer. Run with --run-slow.

One scripted writer serves both roles: GEPA's reflection LM, which always proposes one instruction, and the
machine-building session, which registers the prompt's worked example (a digit copier) in the sandboxed kernel,
verifies it on the host and chooses it. The test checks the plumbing of step 4c end to end, not that the machine helps.
"""

import json
import os

import pytest
from dspy.lm15 import Message, Response, TextPart, Usage
from test_kernel_sandbox import needs_sandbox

from dspy_implant import machine_files as mf
from dspy_implant import writer_prompts
from dspy_implant.registry import TRIGGERS

from fakes import ReflectEngine

pytestmark = [pytest.mark.slow, needs_sandbox]
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")
MODEL = "Qwen/Qwen3-0.6B"
TASK_START = "TASK. A DSPy program runs on a small frozen language model"
INSTRUCTION = "Work it out step by step, writing each computation as `a * b =`, then give only the number as the answer."


class ScriptedWriter(ReflectEngine):
    """GEPA's reflection requests get the fixed instruction; the machine-building session gets its scripted replies."""

    def __init__(self):
        super().__init__(INSTRUCTION)
        self.session = [
            f"I register the worked example.\n```python\n{writer_prompts.WORKED_EXAMPLE}\n```",
            'I verify it on the host.\n```forward\n{"type": "verify", "machine": "digit_copy"}\n```',
            "I choose it.\n```python\nchoose_machines(['digit_copy'], instructions='Write each digit you copy as d=.')\n```",
            "FINAL NOTES. A digit copier, chosen to test the plumbing.",
        ]
        self.session_turns = 0

    def complete(self, request):
        text = "\n".join(m.text or "" for m in request.messages)
        if TASK_START not in text:
            return super().complete(request)
        self.session_turns += 1
        reply = self.session.pop(0) if self.session else "Done."
        return Response(id=None, model="scripted", message=Message.assistant([TextPart(reply)]), finish_reason="stop",
                        usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2))


@pytest.fixture(autouse=True)
def restore_registries():
    before = (set(mf.SPECS), set(TRIGGERS))
    yield
    for names, registry in zip(before, (mf.SPECS, TRIGGERS), strict=True):
        for name in set(registry) - names:
            del registry[name]


def test_compile_with_a_scripted_writer_adds_a_verified_machine_to_the_pool(tmp_path):
    import dspy

    from dspy_implant import ImplantBackend, ImplantOptimizer
    from dspy_implant.arithmetic import make_splits, metric

    engine = ScriptedWriter()
    writer = dspy.LM("scripted/writer", engine=engine, cache=False)
    backend = ImplantBackend(MODEL, device=DEVICE, dtype="float32", temperature=0.0, max_tokens=96, batch_size=8)
    trainset, valset = make_splits(6, 2, seed=0)
    opt = ImplantOptimizer(metric, writer_lm=writer, student_model=backend, machines=["calc_s4"], max_passes=12, holdout=2,
                           run_dir=tmp_path / "run", gepa_kwargs={"max_metric_calls": 6, "reflection_minibatch_size": 2},
                           allow_new_machines=True, writer_kwargs={"max_passes": 2, "gepa_metric_calls": 6, "kernel_timeout": 300})
    compiled = opt.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)
    rep = compiled.implant_report
    w = rep["writer"]
    print(json.dumps({k: v for k, v in w.items() if k != "gepa"}, indent=1, default=str))
    assert engine.session_turns == 4
    assert w["session"]["chosen"] == ["digit_copy"]
    (joined,) = w["new_machines"]
    assert joined.startswith("digit_copy_")
    assert w["pool"][-1] == joined  # the first pruning's kept implants, then the new machine
    assert all(m in mf.LIBRARY for m in w["pool"][:-1])
    assert set(w["kept"]) <= set(w["pool"])
    assert "pruning" in w
    assert w["gepa"]["budget"] == {"max_metric_calls": 6}
    assert (tmp_path / "run" / "machines" / joined / "circuit.npz").exists()
    verdicts = sorted((tmp_path / "run" / "writer" / "work").glob("verify_*.json"))
    assert json.loads(verdicts[-1].read_text())["passed"]
    assert rep["final_check"]["paired"]["items"] == 2
    if joined not in w["kept"]:  # the digit copier never fires on arithmetic: step 4's program and implants stand
        assert w["note"] == "no new machine survived the second pruning: step 4's program and implants are kept"
        assert rep["instructions"] == rep["gepa"]["instructions_after"]
    assert compiled.implants == tuple(w["kept"]) or rep["final_check"]["fallback"]

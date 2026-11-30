"""Save a compiled program on Qwen/Qwen3-0.6B, load it in a fresh process, and get identical greedy outputs (answers,
reasoning and the implants' writes) on 5 questions. Run with --run-slow; uses the cached veto and write directions."""

import gc
import json
import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/gpu-run.md)

QUESTIONS = ["What is 582 × 193?", "Compute 4821 - 9377.", "What is 7341 * 86?", "Calculate 15592288 / 1663.", "What is the capital of Italy?"]
INSTRUCTIONS = ("Answer the question. For arithmetic, write one sentence 'We compute A op B =' with the numbers and the "
                "operator as + - * or /, and stop after '=': a calculator writes the exact result. Then copy it into the answer.")

RUN = """
import json, sys
import dspy
from dspy_implant import load_compiled
compiled = load_compiled(sys.argv[1], dspy.ChainOfThought("question -> answer"))
out = []
for q in json.loads(sys.argv[2]):
    p = compiled(question=q)
    out.append({"answer": p.answer, "reasoning": str(p.reasoning),
                "writes": [[w.offset, w.machine, w.symbol, w.token] for c in p._implant_calls for w in c.writes],
                "implants": list(compiled._backend.implants), "instructions": compiled.program.predict.signature.instructions})
print("RESULT " + json.dumps(out))
"""


def run_all(compiled):
    out = []
    for q in QUESTIONS:
        p = compiled(question=q)
        out.append({"answer": p.answer, "reasoning": str(p.reasoning),
                    "writes": [[w.offset, w.machine, w.symbol, w.token] for c in p._implant_calls for w in c.writes],
                    "implants": list(compiled._backend.implants), "instructions": compiled.program.predict.signature.instructions})
    return out


def test_save_and_reload_in_a_fresh_process_gives_identical_greedy_outputs(tmp_path):
    import dspy
    from dspy_wsp.forward import copy_program

    from dspy_implant import ImplantBackend, ImplantProgram

    # Earlier modules' hosts are gone but their blocks are still in the allocator's cache; on an 8 GiB GPU that is
    # enough to fail this module's load after the rest of the suite has run.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    backend = ImplantBackend("Qwen/Qwen3-0.6B", device=DEVICE, dtype="float32", temperature=0.0, max_tokens=128, implants=["calc_s4"])
    program = dspy.ChainOfThought("question -> answer")
    program.predict.signature = program.predict.signature.with_instructions(INSTRUCTIONS)
    compiled = ImplantProgram(copy_program(program, backend.lm()), backend, implants=["calc_s4"])
    before = run_all(compiled)
    compiled.save(tmp_path / "program.json")

    # Free the parent's host before the fresh process loads its own: on an 8 GiB GPU, two hosts plus their contexts
    # do not fit (the reload is exactly what the test checks, so nothing below needs the parent's model).
    del compiled, backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    proc = subprocess.run([sys.executable, "-c", RUN, str(tmp_path / "program.json"), json.dumps(QUESTIONS)], capture_output=True, text=True, timeout=1800, check=False)
    assert proc.returncode == 0, proc.stderr[-4000:]
    after = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    print(json.dumps(before, indent=1))
    assert after == before
    assert sum(bool(r["writes"]) for r in before) >= 1  # the calculator fired at least once, so the reload restored it

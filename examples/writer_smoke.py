"""Smoke run of the machine-building writer session (v0.2): a writer LM builds, registers and verifies one machine.

The toy task is weekday arithmetic ("Today is Tuesday. What day of the week will it be in 17 days?"), which no library
machine covers. The run measures the program on the practice set, gives the writer a session with the failures, and
reports which machines it registered, which passed verify and which it chose. It succeeds if at least one machine
passed verify.

    uv run python examples/writer_smoke.py --writer-model scripted          # offline: the prompt's worked example, no API calls
    uv run python examples/writer_smoke.py --device cuda --writer-model opencode-go/deepseek-v4.1-flash
    uv run python examples/writer_smoke.py --device cuda --writer-model anthropic/claude-opus-5-5

A real writer needs its key in the environment (OPENCODE_API_KEY, ANTHROPIC_API_KEY, ...). The run folder holds the
writer's transcript (writer/transcript.jsonl), its turns, its machines (writer/work/machines/) and smoke_summary.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # bit-reproducible CPU BLAS; must be set before torch is imported

import argparse
import datetime as dt
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import dspy

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def weekday_examples(n: int, seed: int = 0) -> list[dspy.Example]:
    """Return n questions 'Today is <day>. What day of the week will it be in <k> days?' with the answer day."""
    import dspy

    rng = random.Random(seed)  # noqa: S311 - seeded synthetic questions, not cryptography
    out = []
    for _ in range(n):
        day, k = rng.randrange(7), rng.randrange(2, 60)
        out.append(dspy.Example(question=f"Today is {DAYS[day]}. What day of the week will it be in {k} days?",
                                answer=DAYS[(day + k) % 7]).with_inputs("question"))
    return out


def weekday_metric(example: dspy.Example, pred: dspy.Prediction, trace: object = None) -> dspy.Prediction:  # noqa: ARG001 - DSPy's metric signature
    """Score 1 if the answer names the right day and no other; the feedback names the right day."""
    import dspy

    named = [d for d in DAYS if d.lower() in str(pred.answer).lower()]
    score = float(named == [example.answer])
    return dspy.Prediction(score=score, feedback="correct" if score else f"the answer is {example.answer}; the program said {pred.answer!r}")


def scripted_writer() -> dspy.LM:
    """Return an offline writer that registers the prompt's worked example (a digit copier), verifies it, chooses it and stops."""
    import dspy
    from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events

    from dspy_implant.writer_prompts import WORKED_EXAMPLE

    replies = [
        f"I register the worked example to check the plumbing.\n```python\n{WORKED_EXAMPLE}\n```",
        'I verify it on the host.\n```forward\n{"type": "verify", "machine": "digit_copy"}\n```',
        "I choose it.\n```python\nchoose_machines(['digit_copy'], instructions='Write the digit, then =.')\n```",
        "FINAL NOTES. The scripted writer registered, verified and chose the worked example (a plumbing check, not a solution).",
    ]

    class Engine:
        def complete(self, request: Any) -> Response:  # noqa: ARG002 - dspy's engine interface
            text = replies.pop(0) if replies else "Done."
            return Response(id=None, model="scripted", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

        def stream(self, request: Any) -> Any:
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    return dspy.LM("scripted/writer", engine=Engine(), cache=False)


def make_writer(name: str) -> dspy.LM:
    """Return the writer LM: 'scripted', 'opencode-go/<model>' (examples/opencode_writer.py) or any DSPy model string."""
    import dspy

    if name == "scripted":
        return scripted_writer()
    if name.startswith("opencode-go/"):
        path = Path(__file__).with_name("opencode_writer.py")
        spec = importlib.util.spec_from_file_location("opencode_writer", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.make_writer(name)[0]
    return dspy.LM(name, max_tokens=16_000)


def main(argv: Sequence[str] | None = None) -> dict:
    """Run the smoke session and return its summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writer-model", required=True, help="'scripted' (offline), 'opencode-go/<model>' or a DSPy model string")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--items", type=int, default=16, help="practice questions")
    ap.add_argument("--max-passes", type=int, default=8)
    ap.add_argument("--max-code-runs", type=int, default=60)
    ap.add_argument("--max-turns", type=int, default=None, help="hard cap on writer calls (default: 2 x (max passes + max code runs))")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sandbox", default="auto", choices=["auto", "none"])
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", action="store_true", help="continue an interrupted session in --run-dir")
    args = ap.parse_args(argv)

    import dspy

    from dspy_implant import ImplantBackend
    from dspy_implant import machine_files as mf
    from dspy_implant.harness import Harness
    from dspy_implant.writer_prompts import describe_failures
    from dspy_implant.writer_session import SessionSettings, run_machine_session
    from dspy_implant.writer_tool import Config

    run_dir = Path(args.run_dir or Path("implant_runs") / f"writer-smoke-{dt.datetime.now().astimezone():%Y%m%d-%H%M%S}").resolve()
    backend = ImplantBackend("Qwen/Qwen3-0.6B", device=args.device, dtype=args.dtype, temperature=0.0, max_tokens=args.max_tokens,
                             batch_size=args.batch_size)
    harness = Harness(backend, weekday_metric, weekday_examples(args.items), run_dir=run_dir)
    program = dspy.ChainOfThought("question -> answer")
    best = Config(program, ())
    rows = harness._run(program, (), list(harness.practice.items()), which="baseline")  # noqa: SLF001 - an unbudgeted baseline run
    baseline = harness.summarize(rows)["score"]
    print(f"baseline on {len(rows)} practice questions: {baseline:.3f}")
    settings = SessionSettings(max_passes=args.max_passes, max_code_runs=args.max_code_runs, sandbox=args.sandbox, max_turns=args.max_turns)
    choice = run_machine_session(harness=harness, best=best, metric=weekday_metric, writer_lm=make_writer(args.writer_model),
                                 writer_dir=run_dir / "writer", failures=describe_failures(rows, harness.practice), settings=settings,
                                 task_description="Answer weekday questions: which day of the week it will be in a given number of days.",
                                 resume=args.resume)
    machines = run_dir / "writer" / "work" / "machines"
    state = json.loads((run_dir / "writer" / "tool_state.json").read_text())
    summary = {
        "writer": args.writer_model, "baseline": baseline, "registered": mf.machine_names(machines),
        "passed_verify": sorted(n for n, v in state["verified"].items() if v["passed"]), "chosen": choice.machines,
        "rejected": choice.rejected, "instructions": choice.instructions, "notes": choice.notes, "run_dir": str(run_dir),
    }
    (run_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "notes"}, indent=1))
    print("SMOKE OK: a machine was registered and passed verify" if summary["passed_verify"] else "SMOKE FAILED: no machine passed verify")
    return summary


if __name__ == "__main__":
    sys.exit(0 if main()["passed_verify"] else 1)

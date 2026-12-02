"""ImplantOptimizer with a writer-built machine (v0.2's example task): weekday arithmetic, which no library machine covers.

    uv run python examples/writer_weekday.py --smoke --writer-model scripted          # tiny CPU run, offline scripted writer
    uv run python examples/writer_weekday.py --device cuda --writer-model opencode-go/deepseek-v4.1-flash   # the full run

"Today is Tuesday. What day of the week will it be in 17 days?" -> "Friday". The student is Qwen/Qwen3-0.6B (chat,
thinking off) running dspy.ChainOfThought("question -> answer"). `compile` runs with allow_new_machines=True: after GEPA
and pruning with the library machines (step 4), the writer LM builds machines in its sandboxed kernel for the practice
items that still fail; the verified machines it chooses join the pool, and GEPA and pruning run again. The final check
on the hidden valset pairs the compiled program with the original program, and with step 4's result, the
library-only-plus-prompt program (the `library_only` arm). The second pair is v0.2's success criterion: the compiled
program uses a writer-built machine and beats the library-only result, with a paired 95% CI that excludes 0.

`--writer-model scripted` is an offline stand-in in both of the writer's roles (`dspy_implant.weekday.scripted_writer`):
as GEPA's reflection LM it proposes one fixed instruction, and in the machine-building session it registers a weekday
adder written by hand, verifies it on the host and chooses it. It shows the plumbing, not a writer's result. A real
writer ('opencode-go/<model>' through examples/opencode_writer.py, or any DSPy model string) needs its key in the
environment and bubblewrap for the sandbox: see docs/notes/writer-gpu-run.md. The run prints both paired gains, writes
summary.json to the run folder, and exits 0 only if the compiled program uses a writer-built machine.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # bit-reproducible CPU BLAS; set before torch is imported

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import ModuleType

SMOKE = {"n_train": 12, "holdout": 4, "n_val": 8, "max_passes": 12, "gepa_metric_calls": 12, "writer_gepa_metric_calls": 12,
         "session_passes": 2, "max_code_runs": 8, "machines": "calc_s4", "max_tokens": 256}
FULL = {"n_train": 64, "holdout": 16, "n_val": 300, "max_passes": 30, "gepa_metric_calls": None, "writer_gepa_metric_calls": None,
        "session_passes": 8, "max_code_runs": 60, "machines": "all", "max_tokens": 512}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options not given take their `SMOKE` (with --smoke) or `FULL` value."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help=f"tiny sizes for a CPU run: {SMOKE}")
    ap.add_argument("--writer-model", required=True, help="'scripted' (offline), 'opencode-go/<model>' or a DSPy model string")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="the student (a Hugging Face model id)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32", help="float32 (default) or bfloat16")
    ap.add_argument("--machines", default=None, help="the library pool: 'all' or a comma-separated list of machine names")
    ap.add_argument("--n-train", type=int, default=None, help="trainset size (practice + holdout)")
    ap.add_argument("--holdout", type=float, default=None, help="share (< 1) or count of trainset items held out")
    ap.add_argument("--n-val", type=int, default=None, help="hidden valset size (train + val <= 406 distinct questions)")
    ap.add_argument("--max-passes", type=int, default=None, help="the optimizer's scoring passes")
    ap.add_argument("--gepa-metric-calls", type=int, default=None, help="the first GEPA's max_metric_calls (default: the optimizer's)")
    ap.add_argument("--writer-gepa-metric-calls", type=int, default=None, help="the second GEPA's, after the writer (default: the phase's)")
    ap.add_argument("--session-passes", type=int, default=None, help="forward passes in the writer's session (verify and generate)")
    ap.add_argument("--max-code-runs", type=int, default=None, help="Python runs in the writer's kernel")
    ap.add_argument("--max-turns", type=int, default=None, help="hard cap on writer calls in the session (default: 2 x (passes + code runs))")
    ap.add_argument("--max-tokens", type=int, default=None, help="max new tokens per student call")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sandbox", default="auto", choices=["auto", "none"], help="'none' runs the writer's code unsandboxed: never with a real writer")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    for key, value in (SMOKE if args.smoke else FULL).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.holdout >= 1:
        args.holdout = int(args.holdout)
    args.machines = "all" if args.machines == "all" else [m for m in args.machines.split(",") if m]
    return args


def _writer_smoke() -> ModuleType:
    """Load examples/writer_smoke.py, whose `make_writer` serves 'opencode-go/<model>' and DSPy model strings."""
    spec = importlib.util.spec_from_file_location("writer_smoke", Path(__file__).with_name("writer_smoke.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ci(p: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the parts of a paired comparison a summary keeps, plus whether its 95% CI excludes 0."""
    if p is None:
        return None
    lo, hi = p["ci95"]
    return {"gain": p["gain"], "ci95": [lo, hi], "items": p["items"], "improved": p["improved"], "worsened": p["worsened"],
            "ci_excludes_zero": lo > 0 or hi < 0}


def summarize(rep: Mapping[str, Any], args: argparse.Namespace, writer_name: str) -> dict[str, Any]:
    """Return the run's summary from the compiled program's report."""
    fc, w = rep["final_check"], rep.get("writer") or {}
    library = (fc.get("arms") or {}).get("library_only")
    choice = Path(rep["run_dir"], "writer", "choice.json")
    return {
        "mode": "smoke" if args.smoke else "full", "student": args.model, "device": args.device, "writer": writer_name, "sizes": rep["splits"],
        "implants": rep["implants"], "writer_machines": [m for m in rep["implants"] if m in (w.get("new_machines") or {})],
        "new_machines": w.get("new_machines"), "writer_note": w.get("note"), "instructions": rep["instructions"],
        "valset_original": fc["original"]["score"], "valset_compiled": fc["compiled"]["score"],
        "valset_library_only": library["summary"]["score"] if library else None, "fired_share": fc["compiled"]["fired_share"],
        "vs_original": _ci(fc["paired"]), "vs_library_only": _ci(w.get("vs_library_only")),
        "arms": {name: arm["summary"]["score"] for name, arm in (fc.get("arms") or {}).items()}, "arms_skipped": fc.get("arms_skipped"),
        "passes_used": rep["budget"]["passes_used"], "gepa_metric_calls": rep["gepa"].get("metric_calls_used"),
        "writer_gepa_metric_calls": (w.get("gepa") or {}).get("metric_calls_used"),
        "writer_usage": json.loads(choice.read_text()).get("writer_usage") if choice.exists() else None, "run_dir": rep["run_dir"],
    }


def report_lines(s: Mapping[str, Any]) -> list[str]:
    """Return the lines the run prints from its summary."""
    def pair(p: Mapping[str, Any]) -> str:
        return (f"paired gain {p['gain']:+.3f}, 95% CI [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] "
                f"({'excludes' if p['ci_excludes_zero'] else 'includes'} 0); improved {p['improved']}, worsened {p['worsened']}")

    o = s["vs_original"]
    lines = [f"valset ({o['items']} items): original {s['valset_original']:.3f} -> compiled {s['valset_compiled']:.3f}; {pair(o)}"]
    lib = s["vs_library_only"]
    if lib is not None:
        lines.append(f"library only (step 4) {s['valset_library_only']:.3f} -> compiled {s['valset_compiled']:.3f}; {pair(lib)}")
    else:
        lines.append(f"no library-only comparison: {s['writer_note'] or 'the library_only arm did not run (no pass left)'}")
    lines.append(f"implants kept: {s['implants'] or 'none'}; writer-built: {s['writer_machines'] or 'none'}; writer: {s['writer']}; "
                 f"run folder: {s['run_dir']}")
    lines.append(f"OK: the compiled program uses the writer-built machine(s) {s['writer_machines']}" if s["writer_machines"] else
                 "NOT OK: the compiled program uses no writer-built machine")
    return lines


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Compile the program, print the valset comparisons, write `summary.json` to the run folder and return the summary."""
    args = parse_args(argv)
    import dspy

    from dspy_implant import ImplantBackend, ImplantOptimizer, weekday

    writer = _writer_smoke().make_writer(args.writer_model, scripted=weekday.scripted_writer)
    trainset, valset = weekday.make_splits(args.n_train, args.n_val, seed=args.seed)
    backend = ImplantBackend(args.model, device=args.device, dtype=args.dtype, temperature=0.0, max_tokens=args.max_tokens,
                             batch_size=args.batch_size)
    writer_kwargs = {"max_passes": args.session_passes, "task_description": weekday.TASK_DESCRIPTION}
    if args.max_turns is not None:
        writer_kwargs["max_turns"] = args.max_turns
    if args.writer_gepa_metric_calls:
        writer_kwargs["gepa_metric_calls"] = args.writer_gepa_metric_calls
    optimizer = ImplantOptimizer(weekday.metric, writer_lm=writer, student_model=backend, machines=args.machines, max_passes=args.max_passes,
                                 holdout=args.holdout, run_dir=args.run_dir, seed=args.seed,
                                 gepa_kwargs={"max_metric_calls": args.gepa_metric_calls} if args.gepa_metric_calls else None,
                                 allow_new_machines=True, max_code_runs=args.max_code_runs, sandbox=args.sandbox, writer_kwargs=writer_kwargs)
    compiled = optimizer.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)
    summary = summarize(compiled.implant_report, args, args.writer_model)
    print("\n" + "\n".join(report_lines(summary)))
    Path(summary["run_dir"], "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    sys.exit(0 if main()["writer_machines"] else 1)

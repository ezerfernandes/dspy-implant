"""ImplantOptimizer on GSM-Hard: what prompt optimization adds on top of the calculator implant.

    uv run python examples/gsm_hard.py --smoke --writer-model scripted          # tiny CPU run, offline scripted writer
    uv run python examples/gsm_hard.py --device cuda --writer-model opencode-go/deepseek-v4.1-flash   # the full run

GSM-Hard is GSM8K's test set with larger numbers (`dspy_implant.gsm_hard`; the 1.1 MB dataset downloads once into the
implant cache folder). In the micromachines repo the calculator implant took Qwen3-0.6B-Base from 27% to 35% on it
with an 8-shot prompt and no prompt optimization. Here the student is Qwen/Qwen3-0.6B (chat, thinking off) running
dspy.ChainOfThought("question -> answer") with the calculator `calc_s4` in the pool.

The final check on the hidden valset pairs the compiled program with the original one (default prompt, no implants),
and with the implants-only arm (default prompt, the kept calculator). That arm is the closest analogue here to
micromachines' run (a calculator, no prompt optimization), not a reproduction of it: the host, prompt, machine and
metric tolerance differ (see `dspy_implant.gsm_hard`). The second pair is what the optimizer's prompt adds on top of
the calculator. If pruning drops the calculator, there is no such arm and the run says so.

`--writer-model scripted` is GEPA's offline stand-in that always proposes one fixed instruction
(`gsm_hard.SCRIPTED_INSTRUCTION`): for smoke runs, not results. A real writer ('opencode-go/<model>' through
examples/opencode_writer.py, or any DSPy model string) needs its key in the environment; see docs/gpu-run.md. The run
prints both pairs and writes summary.json to the run folder.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # bit-reproducible CPU BLAS; set before torch is imported

import argparse
import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import ModuleType

SMOKE = {"n_train": 12, "holdout": 4, "n_val": 8, "max_passes": 6, "gepa_metric_calls": 12, "machines": "calc_s4", "max_tokens": 384}
FULL = {"n_train": 200, "holdout": 0.25, "n_val": 300, "max_passes": 30, "gepa_metric_calls": None, "machines": "calc_s4", "max_tokens": 512}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options not given take their `SMOKE` (with --smoke) or `FULL` value."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help=f"tiny sizes for a CPU run: {SMOKE}")
    ap.add_argument("--writer-model", required=True, help="GEPA's reflection LM: 'scripted' (offline), 'opencode-go/<model>' or a DSPy model string")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="the student (a Hugging Face model id)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32", help="float32 (default) or bfloat16")
    ap.add_argument("--machines", default=None, help="the pool: 'all' or a comma-separated list of machine names")
    ap.add_argument("--n-train", type=int, default=None, help="trainset size (practice + holdout)")
    ap.add_argument("--holdout", type=float, default=None, help="share (< 1) or count of trainset items held out")
    ap.add_argument("--n-val", type=int, default=None, help="hidden valset size (train + val <= 1,319 rows)")
    ap.add_argument("--max-passes", type=int, default=None, help="the optimizer's scoring passes")
    ap.add_argument("--gepa-metric-calls", type=int, default=None, help="GEPA's max_metric_calls (default: the optimizer's)")
    ap.add_argument("--max-tokens", type=int, default=None, help="max new tokens per student call")
    ap.add_argument("--batch-size", type=int, default=8)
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


def _pair(p: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the parts of a paired comparison a summary keeps, plus whether its 95% CI excludes 0."""
    if p is None:
        return None
    lo, hi = p["ci95"]
    return {"gain": p["gain"], "ci95": [lo, hi], "items": p["items"], "improved": p["improved"], "worsened": p["worsened"],
            "ci_excludes_zero": lo > 0 or hi < 0}


def summarize(rep: Mapping[str, Any], args: argparse.Namespace, writer_name: str) -> dict[str, Any]:
    """Return the run's summary from the compiled program's report."""
    from dspy_implant.harness import paired_arms

    fc = rep["final_check"]
    arms = fc.get("arms") or {}
    calculator = "implants_only" in arms and bool(rep["implants"])  # with no implant kept, implants_only is the original program
    return {
        "mode": "smoke" if args.smoke else "full", "student": args.model, "device": args.device, "writer": writer_name, "sizes": rep["splits"],
        "pool": rep["pool"], "implants": rep["implants"], "instructions": rep["instructions"],
        "valset_original": fc["original"]["score"], "valset_compiled": fc["compiled"]["score"],
        "valset_implants_only": arms["implants_only"]["summary"]["score"] if calculator else None,
        "arms": {name: arm["summary"]["score"] for name, arm in arms.items()}, "arms_skipped": fc.get("arms_skipped"),
        "vs_original": _pair(fc["paired"]), "vs_implants_only": _pair(paired_arms(rep["run_dir"], "implants_only")) if calculator else None,
        "fired_share": fc["compiled"]["fired_share"], "cut_share": fc["compiled"].get("cut_share"),
        "failures": {"original": fc["original"].get("failures"), "compiled": fc["compiled"].get("failures")},
        "passes_used": rep["budget"]["passes_used"], "gepa_metric_calls": rep["gepa"].get("metric_calls_used"), "run_dir": rep["run_dir"],
    }


def report_lines(s: Mapping[str, Any]) -> list[str]:
    """Return the lines the run prints from its summary."""
    def pair(p: Mapping[str, Any]) -> str:
        return (f"paired gain {p['gain']:+.3f}, 95% CI [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] "
                f"({'excludes' if p['ci_excludes_zero'] else 'includes'} 0); improved {p['improved']}, worsened {p['worsened']}")

    o = s["vs_original"]
    lines = [f"valset ({o['items']} items): original {s['valset_original']:.3f} -> compiled {s['valset_compiled']:.3f}; {pair(o)}"]
    if s["vs_implants_only"] is not None:
        lines.append(f"calculator alone (default prompt + {', '.join(s['implants'])}) {s['valset_implants_only']:.3f} -> compiled "
                     f"{s['valset_compiled']:.3f}; {pair(s['vs_implants_only'])}")
    elif not s["implants"]:
        lines.append("no calculator comparison: pruning kept no implant, so the compiled program is the optimized prompt alone")
    else:
        lines.append("no calculator comparison: the implants-only arm did not run (no pass left)")
    lines.append(f"implants kept: {s['implants'] or 'none'}; fired on {s['fired_share']:.1%} of items; writer: {s['writer']}; "
                 f"run folder: {s['run_dir']}")
    return lines


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Compile the program, print the valset comparisons, write `summary.json` to the run folder and return the summary."""
    args = parse_args(argv)
    import dspy

    from dspy_implant import ImplantBackend, ImplantOptimizer, gsm_hard
    from dspy_implant.arithmetic import scripted_writer

    writer = _writer_smoke().make_writer(args.writer_model, scripted=lambda: scripted_writer(gsm_hard.SCRIPTED_INSTRUCTION))
    trainset, valset = gsm_hard.make_splits(args.n_train, args.n_val, seed=args.seed)
    backend = ImplantBackend(args.model, device=args.device, dtype=args.dtype, temperature=0.0, max_tokens=args.max_tokens,
                             batch_size=args.batch_size)
    optimizer = ImplantOptimizer(gsm_hard.metric, writer_lm=writer, student_model=backend, machines=args.machines, max_passes=args.max_passes,
                                 holdout=args.holdout, run_dir=args.run_dir, seed=args.seed,
                                 gepa_kwargs={"max_metric_calls": args.gepa_metric_calls} if args.gepa_metric_calls else None)
    compiled = optimizer.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)
    summary = summarize(compiled.implant_report, args, args.writer_model)
    print("\n" + "\n".join(report_lines(summary)))
    Path(summary["run_dir"], "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()

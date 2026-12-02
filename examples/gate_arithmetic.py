"""Fit the call gate (v0.3, bead p1v.3) and check it on arithmetic plus number questions.

    uv run python examples/gate_arithmetic.py --smoke                                            # tiny CPU run, frozen host
    uv run python examples/gate_arithmetic.py --device cuda --from-run implant_runs/rl-arith-1   # the GPU run (docs/rl-gpu-run.md)

1. Host and prompt. With --from-run, the run folder of examples/rl_arithmetic.py gives the RL host (its LoRA adapter,
   with the veto it was trained with), the compiled prompt, the kept implants, the split sizes and the seed. Without it,
   the base host with the scripted instruction (v0.1's offline compiled prompt) and calc_s4.
2. Fit. The practice arithmetic (the run's trainset, from the same seed) and `--n-fit-questions` number questions
   (`dspy_implant.gate.questions`) of the `--fit-families` (larger and smaller; "more digits" is held out for the check)
   are decoded greedily with the implants attached and no gate. Each fire gives the host's post-norm state where it
   starts, labelled true (it wrote the gold answer) or false (`dspy_implant.gate.fires`). `fit_gate` fits the probe,
   bound to the host; the gate is saved as <run dir>/gate.pt.
3. Check. On the hidden arithmetic valset (the run's, same seed and sizes) plus `--n-val-questions` new number
   questions of every family, the compiled program runs with and without the gate in the harness's paired check (same
   seeds, same run). Without --from-run the original program (seed prompt, no implant) runs too; with it, the run's own
   final-check rows give the original and RL-alone arms on arithmetic. One more ungated decode of the check items gives
   every fire's state, so the gate's decision on each is scored: the true-fire pass rate and the false-fire block rate.
4. It prints the false fires with and without the gate, the gate's rates, the arithmetic scores and paired gains, and
   writes summary.json in the run folder.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # bit-reproducible CPU BLAS; set before torch is imported

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_arithmetic import paired_line  # the RL example's printed paired line

if TYPE_CHECKING:
    from collections.abc import Sequence

SMOKE = {"n_train": 8, "n_val": 4, "n_fit_questions": 8, "n_val_questions": 4, "max_tokens": 96, "batch_size": 8}
FULL = {"n_train": 200, "n_val": 300, "n_fit_questions": 200, "n_val_questions": 300, "max_tokens": 512, "batch_size": 8}
DEFINITION = ("A fire is one span of consecutive completion tokens that one machine writes in one LM call; its value is the "
              "text it decides without its control symbols (the space after '=' and the end-of-number veto). A fire is false "
              "when its value is not the item's gold answer, and true when it is. Every item here takes at most one calculation "
              "(an arithmetic question exactly one, a op b; a number question none), so a false fire computed something the "
              "question did not ask for; on a number question no real calculation on its two numbers gives the answer, so in "
              "practice every fire there is false.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options not given take their `SMOKE` (with --smoke) or `FULL` value, or the run's."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help=f"tiny sizes: {SMOKE}")
    ap.add_argument("--from-run", default=None, help="an examples/rl_arithmetic.py run folder: its RL host, prompt, implants, splits and rows")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--threads", type=int, default=8, help="torch threads on a CPU")
    ap.add_argument("--n-train", type=int, default=None, help="arithmetic trainset size (default: the run's practice + holdout)")
    ap.add_argument("--n-val", type=int, default=None, help="arithmetic valset size (default: the run's)")
    ap.add_argument("--n-fit-questions", type=int, default=None, help="number questions the gate is fit on")
    ap.add_argument("--n-val-questions", type=int, default=None, help="new number questions in the check (every family)")
    ap.add_argument("--fit-families", default="larger,smaller", help="number-question families the gate is fit on")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--pass-true", type=float, default=0.995, help="share of training true fires the threshold passes")
    ap.add_argument("--l2", type=float, default=0.1, help="the probe's L2 weight (0.1: the reference's BBH probe)")
    ap.add_argument("--fit-holdout", type=float, default=0.2, help="share of fit items held out to report the probe's test rates")
    ap.add_argument("--seed", type=int, default=None, help="the arithmetic splits' seed (default: the run's, else 0)")
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args(argv)
    for key, value in (SMOKE if args.smoke else FULL).items():
        if getattr(args, key) is None and not (args.from_run and key in ("n_train", "n_val")):
            setattr(args, key, value)
    return args


def from_run(args: argparse.Namespace) -> dict[str, Any]:
    """Read what the gate needs from an RL run folder: host adapter, prompt, implants, split sizes, seed and final-check rows."""
    run = Path(args.from_run).resolve()
    report = json.loads((run / "report.json").read_text())
    state = json.loads((run / "state.json").read_text())
    adapter = (report.get("rl") or {}).get("host_adapter")
    if not adapter or not Path(adapter).exists():
        adapter = str(run / "rl" / "host" / "rl")
    if not Path(adapter).exists():
        sys.exit(f"{run}: no trained host at {adapter} (was the run's RL host kept?)")
    rows = {}
    for arm in ("original", "compiled", "rl_alone"):
        path = run / "final_check" / f"{arm}.jsonl"
        if path.exists():
            rows[arm] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    splits = report["splits"]
    return {"dir": str(run), "host_adapter": adapter, "instructions": report["instructions"], "implants": report["implants"],
            "n_train": splits["practice"] + splits["holdout"], "n_val": splits["valset"], "seed": state.get("seed", 0), "rows": rows}


def program_with(instructions: dict[str, str] | None) -> Any:
    """dspy.ChainOfThought("question -> answer") with `instructions` (predictor name -> text), as compiled."""
    import dspy

    program = dspy.ChainOfThought("question -> answer")
    for name, p in program.named_predictors():
        if instructions and name in instructions:
            p.signature = p.signature.with_instructions(instructions[name])
    return program


def paired_on(rows_a: list[dict], rows_b: list[dict], ids: set[str]) -> dict[str, Any]:
    """Paired comparison of rows_b against rows_a on the items `ids` (the harness's per-item scores), with its 95% CI."""
    from dspy_wsp import stats
    from dspy_wsp.forward import ForwardTool

    from dspy_implant.harness import Z95

    pick = ForwardTool._scores  # noqa: SLF001 - the harness's per-item grouping
    p = stats.paired(pick([r for r in rows_a if r["id"] in ids]), pick([r for r in rows_b if r["id"] in ids]))
    p["ci95"] = [p["gain"] - Z95 * p["se"], p["gain"] + Z95 * p["se"]]
    return p


def score_on(rows: list[dict], ids: set[str]) -> float:
    """Mean score of `rows` on the items `ids`."""
    picked = [r["score"] for r in rows if r["id"] in ids]
    return sum(picked) / len(picked) if picked else float("nan")


def kept(off: int, on: int) -> dict[str, Any]:
    """Return the true fires with the gate off and on (harness rows, every LM call) and the share kept."""
    return {"gate_off": off, "gate_on": on, "share": on / off if off else float("nan")}


def fires_line(name: str, off: dict[str, Any], on: dict[str, Any]) -> str:
    """Format one kind's false fires without and with the gate."""
    def one(s: dict[str, Any]) -> str:
        return f"{s['false']} false in {s['items_with_false_fire']}/{s['items']} items ({100 * s['share_with_false_fire']:.1f}%), {s['true']} true"

    return f"  {name:<17} gate off: {one(off)}  ->  gate on: {one(on)}"


def setup(args: argparse.Namespace) -> SimpleNamespace:
    """Build the backend, the student program and the four item sets (fit and check, arithmetic and number questions)."""
    import torch

    from dspy_implant import ImplantBackend
    from dspy_implant.arithmetic import SCRIPTED_INSTRUCTION, make_splits
    from dspy_implant.gate.questions import make_number_questions

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    run = from_run(args) if args.from_run else None
    n_train = args.n_train or (run["n_train"] if run else FULL["n_train"])
    n_val = args.n_val or (run["n_val"] if run else FULL["n_val"])
    seed = args.seed if args.seed is not None else (run["seed"] if run else 0)
    c = SimpleNamespace(args=args, run=run, seed=seed, implants=run["implants"] if run else ["calc_s4"],
                        instructions=run["instructions"] if run else {"predict": SCRIPTED_INSTRUCTION},
                        run_dir=Path(args.run_dir or Path("implant_runs") / time.strftime("gate-%Y%m%d-%H%M%S")).resolve(), t0=time.perf_counter())
    c.backend = ImplantBackend(args.model, implants=c.implants, host_adapter=run["host_adapter"] if run else None, device=args.device,
                               dtype=args.dtype, temperature=0.0, batch_size=args.batch_size, max_tokens=args.max_tokens)
    c.trainset, c.valset = make_splits(n_train, n_val, seed=seed)
    c.fit_questions = make_number_questions(args.n_fit_questions, seed=f"gate-fit:{seed}", families=args.fit_families.split(","))
    c.val_questions = make_number_questions(args.n_val_questions, seed=f"gate-val:{seed}", exclude=[q.question for q in c.fit_questions])
    c.student = program_with(c.instructions)
    if run and "compiled" in run["rows"]:  # the run's valset must be the one rebuilt here
        theirs = {r["id"]: r["inputs"]["question"] for r in run["rows"]["compiled"]}
        mismatch = [f"val_{i}" for i, ex in enumerate(c.valset) if theirs.get(f"val_{i}") != ex.question]
        if mismatch or len(theirs) != n_val:
            sys.exit(f"the run's valset differs from make_splits({n_train}, {n_val}, seed={seed}) at {mismatch[:3]}: pass --n-train/--n-val/--seed")
    log(c, f"host {args.model}{' + ' + run['host_adapter'] if run else ''}, implants {c.implants}; fit on {n_train} arithmetic + "
           f"{len(c.fit_questions)} number questions, check on {n_val} + {len(c.val_questions)}")
    return c


def log(c: SimpleNamespace, msg: str) -> None:
    """Print a progress line with the seconds since the start."""
    print(f"[{time.perf_counter() - c.t0:7.1f}s] {msg}", flush=True)


def fit(c: SimpleNamespace) -> Any:
    """Collect the fit items' fire states (no gate), fit the gate on them, bound to the host, and save it."""
    from dspy_implant.gate import collect_fire_states, fit_gate

    items = list(c.trainset) + c.fit_questions
    states, _ = collect_fire_states(c.backend, c.student, items, implants=c.implants, max_tokens=c.args.max_tokens,
                                    on_batch=lambda done, total: log(c, f"fit decodes {done}/{total}"))
    n = len(c.trainset)
    seen = {kind: {"true": sum(s.true for s in states if pick(s.item)), "false": sum(not s.true for s in states if pick(s.item))}
            for kind, pick in (("arithmetic", lambda i: i < n), ("number_questions", lambda i: i >= n))}
    a = c.args
    gate = fit_gate(states, host_key=c.backend.host_key, holdout=a.fit_holdout, pass_true=a.pass_true, l2=a.l2, seed=c.seed)
    gate.info["fires_seen"] = seen
    gate.save(c.run_dir / "gate.pt")
    log(c, f"fit: fires seen {seen}; probes {sorted(gate.probes) or 'none'}; {json.dumps(gate.info['fit'], default=str)}")
    return gate


def check(c: SimpleNamespace, gate: Any) -> dict[str, Any]:
    """Run the compiled program with and without the gate (and the original program) on the check items, paired.

    Then decode the check items once more with no gate and score the gate's decision on each fire.
    """
    import dspy
    from dspy_wsp.forward import copy_program

    from dspy_implant.arithmetic import metric
    from dspy_implant.gate import GatedProgram, collect_fire_states, gate_rates
    from dspy_implant.harness import Harness

    items = list(c.valset) + c.val_questions
    h = Harness(c.backend, metric, list(c.trainset), valset=items, max_passes=1, run_dir=c.run_dir, seed=c.seed, adapter=dspy.ChatAdapter())
    lm = c.backend.lm()

    def program(student: dspy.Module, gate: Any, implants: Sequence[str]) -> GatedProgram:
        return GatedProgram(copy_program(student, lm), c.backend, gate=gate, adapter=dspy.ChatAdapter(), implants=implants)

    arms = {} if c.run else {"original_program": (program(program_with(None), None, ()), ())}  # with --from-run: the run's rows
    log(c, "checking: gate off, gate on" + (", original program" if arms else ""))
    gate.counts.clear()
    final = h.final_check((program(c.student, None, c.implants), c.implants), (program(c.student, gate, c.implants), c.implants), arms=arms)
    blocked = {m: dict(n) for m, n in gate.counts.items()}  # the gate-on arm's decisions: the other arms run without it
    rows = {which: [json.loads(line) for line in (c.run_dir / "final_check" / f"{which}.jsonl").read_text().splitlines() if line.strip()]
            for which in ("original", "compiled", *arms)}
    log(c, "check done; scoring the gate's decision on every fire of an ungated decode of the check items")
    states, _ = collect_fire_states(c.backend, c.student, items, implants=c.implants, max_tokens=c.args.max_tokens,
                                    on_batch=lambda done, total: log(c, f"check decodes {done}/{total}"))
    n = len(c.valset)
    rates = {"arithmetic": gate_rates(gate, [s for s in states if s.item < n]),
             "number_questions": gate_rates(gate, [s for s in states if s.item >= n]), "all": gate_rates(gate, states)}
    # the harness names the pair "original" (here: gate off) and "compiled" (gate on)
    return {"off": rows["original"], "on": rows["compiled"], "original_program": rows.get("original_program"), "blocked": blocked,
            "rates": rates, "final_check": {k: final[k] for k in ("original", "compiled")} | {"arms": final.get("arms", {})}}


def report(c: SimpleNamespace, gate: Any, k: dict[str, Any]) -> dict[str, Any]:
    """Build the summary: false fires per kind and family, scores, paired gains, the silence check and acceptance."""
    from dspy_implant.gate import fire_summary
    from dspy_implant.gate.questions import FAMILIES

    n = len(c.valset)
    ids = {"arithmetic": {f"val_{i}" for i in range(n)}, "number_questions": {f"val_{n + i}" for i in range(len(c.val_questions))}}
    ids["all"] = ids["arithmetic"] | ids["number_questions"]
    for family in FAMILIES:
        ids[f"questions:{family}"] = {f"val_{n + i}" for i, q in enumerate(c.val_questions) if q.family == family}
    golds = {f"val_{i}": ex.answer for i, ex in enumerate(list(c.valset) + c.val_questions)}
    fires = {state: {kind: fire_summary(k[state], {i: golds[i] for i in s}) for kind, s in ids.items()} for state in ("off", "on")}
    baselines = {"original": k["original_program"] or (c.run["rows"].get("original") if c.run else None),
                 "rl_alone": c.run["rows"].get("rl_alone") if c.run else None}
    baselines = {name: rows for name, rows in baselines.items() if rows}
    arith = ids["arithmetic"]
    scores = {kind: {"gate_off": score_on(k["off"], s), "gate_on": score_on(k["on"], s)} for kind, s in ids.items() if kind != "all" and s}
    scores["arithmetic"] |= {name: score_on(rows, arith) for name, rows in baselines.items()}
    paired = {"arithmetic: gate on vs gate off": paired_on(k["off"], k["on"], arith),
              "number questions: gate on vs gate off": paired_on(k["off"], k["on"], ids["number_questions"])}
    for name, rows in baselines.items():
        paired |= {f"arithmetic: compiled ({state}) vs {name}": paired_on(rows, k[state], arith) for state in ("off", "on")}
    text_off = {r["id"]: [x["completion"] for x in r["calls"]] for r in k["off"]}
    changed = {r["id"] for r in k["on"] if [x["completion"] for x in r["calls"]] != text_off.get(r["id"])}
    reproduced = None
    if c.run and "compiled" in c.run["rows"]:
        theirs = {r["id"]: [x["completion"] for x in r["calls"]] for r in c.run["rows"]["compiled"]}
        reproduced = sum(text_off.get(i) == theirs.get(i) for i in arith) / len(arith)
    a = c.args
    return {
        "mode": "smoke" if a.smoke else "full", "student": a.model, "device": a.device, "from_run": c.run["dir"] if c.run else None,
        "host_adapter": c.run["host_adapter"] if c.run else None, "implants": c.implants, "instructions": c.instructions, "seed": c.seed,
        "sizes": {"fit_arithmetic": len(c.trainset), "fit_questions": len(c.fit_questions), "val_arithmetic": n, "val_questions": len(c.val_questions)},
        "fit_families": a.fit_families.split(","), "definition": DEFINITION, "gate": str(gate.path), "host_key": gate.host_key, "fit": gate.info,
        "fires": {"gate_off": fires["off"], "gate_on": fires["on"]}, "gate_rates_first_calls": k["rates"],
        "true_fires_kept_every_call": {"arithmetic": kept(fires["off"]["arithmetic"]["true"], fires["on"]["arithmetic"]["true"])},
        "blocked_spans": k["blocked"], "scores": scores,
        "paired": paired,
        "silence": {"items_changed_by_the_gate": len(changed), "changed_items_all_fired_without_it": changed <= {r["id"] for r in k["off"] if r.get("fired")}},
        "gate_off_reproduces_the_runs_compiled_arm": reproduced,
        "acceptance": {"false_fires_lower": fires["on"]["all"]["false"] < fires["off"]["all"]["false"],
                       "arithmetic_not_lower": paired["arithmetic: gate on vs gate off"]["gain"] >= 0,
                       "arithmetic_items_worsened": paired["arithmetic: gate on vs gate off"]["worsened"]},
        "final_check": k["final_check"], "run_dir": str(c.run_dir),
    }


def print_summary(s: dict[str, Any]) -> None:
    """Print the summary's lines."""
    from dspy_implant.gate.questions import FAMILIES

    off, on = s["fires"]["gate_off"], s["fires"]["gate_on"]
    print("\nfalse fires (calculator fires that did not write the gold answer), without and with the gate:")
    for kind in ("number_questions", "arithmetic", "all", *(f"questions:{f}" for f in FAMILIES)):
        if off[kind]["items"]:
            print(fires_line(kind.replace("questions:", "  "), off[kind], on[kind]))
    for kind, r in s["gate_rates_first_calls"].items():
        print(f"the gate on every ungated first-call fire, {kind}: passes {r['true_passed']}/{r['true']} true fires ({r['true_pass_rate']:.3f}), "
              f"blocks {r['false_blocked']}/{r['false']} false ones ({r['false_block_rate']:.3f})")
    k = s["true_fires_kept_every_call"]["arithmetic"]
    print(f"arithmetic true fires kept in the gate-on arm, every call: {k['gate_on']}/{k['gate_off']} ({k['share']:.3f})")
    print(f"spans decided and blocked in the gate-on arm: {s['blocked_spans']}")
    print(f"valset scores: {json.dumps({k: {a: round(v, 3) for a, v in x.items()} for k, x in s['scores'].items()})}")
    for name, p in s["paired"].items():
        print(paired_line(name, p))
    rep = s["gate_off_reproduces_the_runs_compiled_arm"]
    print(f"items the gate changed: {s['silence']['items_changed_by_the_gate']} (all fired without it: "
          f"{s['silence']['changed_items_all_fired_without_it']})" + (f"; gate-off completions equal to the run's compiled arm: {rep:.3f}" if rep is not None else ""))
    print(f"acceptance: {s['acceptance']}")
    print(f"gate: {s['gate']}; run folder: {s['run_dir']}")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Fit the gate, run the paired check with and without it, print the results and write summary.json."""
    c = setup(parse_args(argv))
    gate = fit(c)
    summary = report(c, gate, check(c, gate))
    print_summary(summary)
    (c.run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


if __name__ == "__main__":
    main()

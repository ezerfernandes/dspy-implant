"""The writer's forward tool for building machines: dspy-wsp's ForwardTool request handling, for implants.

The writer sends one JSON object per ```forward block. Two operations, each costing one forward pass:

* `generate`: run the program on practice items with an implant set and an optional instruction override (the
  "candidate"), with the current best configuration ("best"), or both on the same items and seeds ("both"), which
  adds a paired comparison. Every answer is scored with the metric; each row records the LM calls and the implants'
  writes, and the rows are written to the work folder (`gen_<k>.jsonl`).
* `verify`: run the verifier (dspy_implant.verifier) on a machine the writer registered in its kernel.

A request that is refused (bad JSON, unknown fields, unknown items or machines, too many generations) costs nothing,
and neither does a pass that fails in the backend. A writer-built machine can be attached only after it passed
`verify`, and only while its folder still holds exactly what was verified (the folder's fingerprint).

    {"type": "generate", "model": "both", "problems": "all", "n": 1, "implants": ["calc_s4", "letters"],
     "instructions": "Count the letters one by one, then ..."}
    {"type": "verify", "machine": "letters"}
    {"file": "request.json"}   (a request saved in the work folder)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dspy_wsp import stats
from dspy_wsp.forward import RequestError, copy_program

from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf
from dspy_implant.harness import Z95
from dspy_implant.registry import resolve_machines

if TYPE_CHECKING:
    from collections.abc import Callable

    import dspy
    from dspy_wsp.budget import Budget

    from dspy_implant.harness import Harness

logger = logging.getLogger(__name__)

MODELS = ("candidate", "best", "both")
GENERATE_FIELDS = {"type", "model", "problems", "n", "implants", "instructions"}
FAILED = "FORWARD REQUEST FAILED (not counted): "
REQUEST_FILE_BYTES = 1 << 20  # a request saved in the work folder


@dataclass(frozen=True)
class ToolLimits:
    """Per-pass limits, as dspy-wsp's ForwardTool."""

    max_generations: int = 512
    max_generations_both: int = 256  # per configuration


@dataclass
class Config:
    """A configuration the tool runs: a program (with its instructions) and the implants attached to the host.

    `program` is a plain DSPy program: the tool attaches the implants itself for every run.
    """

    program: dspy.Module
    implants: tuple[str, ...] = ()


class ImplantForwardTool:
    """Handle the writer's forward requests against a harness (its backend, metric, practice set and seed).

    Args:
        harness: the run's Harness; its practice split is what `generate` runs on.
        best: the current best configuration, which "best" and "both" run.
        machines_dir: the kernel's WORK/machines folder.
        work_dir: where the rows and verdicts are written for the writer to read.
        budget: if given, the tool refuses a request when no pass is left and counts each pass that runs. Leave it out
            when the caller counts (dspy-wsp's Session counts the passes `handle` reports as counted).
        verify: machine name -> Verdict (default: `verifier.verify_on_backend` on the harness's backend).

    """

    def __init__(self, *, harness: Harness, best: Config, machines_dir: str | Path, work_dir: str | Path, budget: Budget | None = None,
                 limits: ToolLimits | None = None, verify: Callable[[str], vf.Verdict] | None = None, verify_limits: vf.Limits | None = None) -> None:
        """Bind the tool to a harness and the current best configuration."""
        self.harness = harness
        self.backend = harness.backend
        self.best = best
        self.machines_dir = Path(machines_dir)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir = self.work_dir.resolve()  # chosen by the host; files in it are then opened without following links
        self.budget = budget
        self.limits = limits or ToolLimits()
        self._verify = verify or (lambda name: vf.verify_on_backend(self.backend, self.machines_dir, name, limits=verify_limits))
        self.verified: dict[str, vf.Verdict] = {}

    # --- entry point ----------------------------------------------------------------
    def handle(self, body: str, k: int) -> tuple[str, bool]:
        """Run one request. Returns (message for the writer, whether the pass counted)."""
        if self.budget is not None and self.budget.passes_left <= 0:
            return f"{FAILED}no forward passes are left", False
        t0 = time.time()
        try:
            summary = self._dispatch(self._request(body), k)
        except RequestError as e:
            return f"{FAILED}{e}", False
        except Exception as e:  # a backend failure is not the writer's fault
            logger.exception("forward pass %s failed", k)
            return f"{FAILED}{type(e).__name__}: {e}", False
        summary["seconds"] = round(time.time() - t0, 1)
        out = f"RESULT of forward pass {k}:\n```\n{json.dumps(summary, indent=1, default=str)}\n```"
        if self.budget is not None:
            self.budget.passes_used += 1
            out += f"\n[forward passes used: {self.budget.passes_used} of {self.budget.max_passes}]"
        return out, True

    def _dispatch(self, req: dict, k: int) -> dict:
        kind = req.get("type")
        if kind == "generate":
            return self.generate(req, k)
        if kind == "verify":
            return self.verify(req, k)
        msg = '"type" must be "generate" or "verify"'
        raise RequestError(msg)

    def _request(self, body: str) -> dict:
        try:
            req = json.loads(body)
        except json.JSONDecodeError as e:
            msg = f"invalid JSON: {e}"
            raise RequestError(msg) from None
        if not isinstance(req, dict):
            msg = "the forward block must contain one JSON object"
            raise RequestError(msg)
        if set(req) == {"file"}:
            req = self._request_from_file(req["file"])
        return req

    def _request_from_file(self, name: object) -> dict:
        """Read a request the writer saved as JSON in its work folder, so long instructions can be built in code.

        The file is read without following links (`machine_files.read_file`): the writer could link it to any host file.
        """
        try:
            raw = mf.read_file(self.work_dir, name, max_bytes=REQUEST_FILE_BYTES)  # type: ignore[arg-type] - checked there
        except mf.MachineError as e:
            msg = f'"file" must name a plain file directly in the work folder {self.work_dir}: {e}'
            raise RequestError(msg) from None
        if raw is None:
            msg = f'"file": there is no file {name!r} in the work folder {self.work_dir}'
            raise RequestError(msg)
        try:
            req = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            msg = f"the request file is not valid JSON: {e}"
            raise RequestError(msg) from None
        if not isinstance(req, dict) or "file" in req:
            msg = "the request file must contain one JSON request object"
            raise RequestError(msg)
        return req

    # --- generate -------------------------------------------------------------------
    def generate(self, req: dict, k: int) -> dict:
        """Run the candidate, the best configuration, or both (paired) on practice items."""
        unknown = sorted(set(req) - GENERATE_FIELDS)
        if unknown:
            msg = f"unknown fields {unknown}; a generate request takes {sorted(GENERATE_FIELDS)}"
            raise RequestError(msg)
        model = req.get("model", "candidate")
        if model not in MODELS:
            msg = '"model" must be "candidate", "best" or "both"'
            raise RequestError(msg)
        if model == "best" and ({"implants", "instructions"} & set(req)):
            msg = '"best" runs the current best configuration; "implants" and "instructions" describe the candidate ("candidate" or "both")'
            raise RequestError(msg)
        items = self._items(req.get("problems"))
        n = req.get("n", 1)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            msg = '"n" must be a positive integer'
            raise RequestError(msg)
        total = len(items) * n
        cap = self.limits.max_generations_both if model == "both" else self.limits.max_generations
        if total > cap:
            msg = f"{total} generations requested; at most {cap}" + (' per configuration with "both"' if model == "both" else "")
            raise RequestError(msg)
        configs = {"best": self.best}
        if model != "best":
            implants = self._implants(req.get("implants", list(self.best.implants)))
            configs["candidate"] = Config(self._with_instructions(self.best.program, req.get("instructions")), implants)
        runs = ["best", "candidate"] if model == "both" else [model]
        summary: dict[str, Any] = {"type": "generate", "model": model, "generations": total,
                                   "implants": {which: list(configs[which].implants) for which in runs}, "files": []}
        results = {}
        for which in runs:
            rows = self._run(configs[which], items, n, which)
            name = f"gen_{k}_{which}.jsonl" if model == "both" else f"gen_{k}.jsonl"
            path = mf.write_file(self.work_dir, name, "".join(json.dumps(r, default=str) + "\n" for r in rows).encode())
            summary["files"].append(str(path))
            results[which] = rows
        if model == "both":
            summary["best"] = self.harness.summarize(results["best"])
            summary["candidate"] = self.harness.summarize(results["candidate"])
            paired = stats.paired(self._scores(results["best"]), self._scores(results["candidate"]))
            paired["ci95"] = [paired["gain"] - Z95 * paired["se"], paired["gain"] + Z95 * paired["se"]]
            summary["paired"] = paired
        else:
            summary.update(self.harness.summarize(results[model]))
        return summary

    def _items(self, problems: object) -> list[tuple[str, dspy.Example]]:
        practice = self.harness.practice
        if problems == "all":
            return list(practice.items())
        if not isinstance(problems, list) or not problems or not all(isinstance(i, str) for i in problems):
            msg = '"problems" must be "all" or a non-empty list of practice ids'
            raise RequestError(msg)
        unknown = [i for i in problems if i not in practice]
        if unknown:
            msg = f"unknown practice ids: {unknown[:5]}{' ...' if len(unknown) > 5 else ''}"  # noqa: PLR2004 - show five
            raise RequestError(msg)
        return [(i, practice[i]) for i in problems]

    def _implants(self, names: object) -> tuple[str, ...]:
        """Validate an implant set: library machines, or writer-built machines that passed `verify` and have not changed since."""
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            msg = '"implants" must be a list of machine names'
            raise RequestError(msg)
        for name in names:
            if name in mf.LIBRARY:
                continue
            verdict = self.verified.get(name)
            if verdict is None:
                msg = f"{name!r} is not a library machine, and no machine of that name has passed verify in this session"
                raise RequestError(msg)
            try:
                current = mf.read_machine(self.machines_dir, name).fingerprint
            except mf.MachineError as e:
                msg = f"{name!r} cannot be read: {e}"
                raise RequestError(msg) from None
            if current != verdict.fingerprint:
                msg = f"{name!r} changed since it passed verify (it was registered again); verify it again"
                raise RequestError(msg)
        try:
            return resolve_machines(names)
        except ValueError as e:
            raise RequestError(str(e)) from None

    @staticmethod
    def _with_instructions(program: dspy.Module, instructions: object) -> dspy.Module:
        """Return a copy of `program` with new instructions: a text (a single-predictor program) or {predictor name: text}."""
        if instructions is None:
            return program
        new = copy_program(program)
        predictors = dict(new.named_predictors())
        if isinstance(instructions, str):
            if len(predictors) != 1:
                msg = f'this program has {len(predictors)} predictors ({sorted(predictors)}); give "instructions" as {{name: text}}'
                raise RequestError(msg)
            instructions = {next(iter(predictors)): instructions}
        if not isinstance(instructions, dict) or not all(isinstance(t, str) and t.strip() for t in instructions.values()):
            msg = '"instructions" must be a non-empty text or an object {predictor name: non-empty text}'
            raise RequestError(msg)
        unknown = sorted(set(instructions) - set(predictors))
        if unknown:
            msg = f"unknown predictors {unknown}; the program's predictors are {sorted(predictors)}"
            raise RequestError(msg)
        for name, text in instructions.items():
            predictors[name].signature = predictors[name].signature.with_instructions(text)
        return new

    def _run(self, config: Config, items: list[tuple[str, dspy.Example]], n: int, which: str) -> list[dict]:
        h = self.harness
        samples, h.samples = h.samples, n
        try:
            return h._run(config.program, tuple(config.implants), items, which=which)  # noqa: SLF001 - the harness's run, without its pass budget
        finally:
            h.samples = samples

    @staticmethod
    def _scores(rows: list[dict]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for r in rows:
            out.setdefault(r["id"], []).append(r["score"])
        return out

    # --- verify ---------------------------------------------------------------------
    def verify(self, req: dict, k: int) -> dict:
        """Run the verifier on a registered machine. A machine that passes can then be attached in `generate`."""
        unknown = sorted(set(req) - {"type", "machine"})
        if unknown:
            msg = f'unknown fields {unknown}; a verify request takes "machine"'
            raise RequestError(msg)
        name = req.get("machine")
        try:
            mf.check_name(name)
        except mf.MachineError as e:
            raise RequestError(str(e)) from None
        if name in self.best.implants:  # the best configuration and its paired baseline must keep the version they were built on
            msg = f"{name!r} is part of the current best configuration; register the new version under a new name"
            raise RequestError(msg)
        registered = mf.machine_names(self.machines_dir)
        if name not in registered:
            msg = f"no registered machine named {name!r}; registered: {registered or 'none'} (register_machine in the kernel)"
            raise RequestError(msg)
        logger.info("verifying %s (a new set of output tokens first needs a one-off solve of their write directions)", name)
        verdict = self._verify(name)
        if verdict.passed:
            self.verified[name] = verdict
            self._forget(name)
        else:
            self.verified.pop(name, None)
        path = mf.write_file(self.work_dir, f"verify_{k}.json", json.dumps(verdict.to_dict(), indent=1).encode())
        return {"type": "verify", "machine": name, "passed": verdict.passed, "fingerprint": verdict.fingerprint,
                "report": verdict.summary().splitlines(), "file": str(path)}

    def _forget(self, name: str) -> None:
        """Drop the backend's cached build of `name`, so the next attach builds the version that was just verified."""
        cache = getattr(self.backend, "_machines", None)
        if isinstance(cache, dict):
            cache.pop(name, None)

    def verified_machine(self, name: str) -> mf.LoadedMachine | None:
        """Return machine `name` exactly as it passed verify (what is installed and what should be saved), or None."""
        verdict = self.verified.get(name)
        return verdict.machine if verdict is not None else None

    def verified_machines(self) -> list[str]:
        """Return the writer-built machines that passed verify and whose folders still hold what was verified."""
        out = []
        for name, verdict in self.verified.items():
            try:
                if mf.read_machine(self.machines_dir, name).fingerprint == verdict.fingerprint:
                    out.append(name)
            except mf.MachineError:
                continue
        return out

    def describe(self) -> str:
        """Summarize the writer's machines for a handoff: registered, verified (attachable), and changed since verify."""
        registered = mf.machine_names(self.machines_dir)
        verified = self.verified_machines()
        lines = [f"registered: {', '.join(registered) or 'none'}", f"passed verify (attachable): {', '.join(verified) or 'none'}"]
        stale = [n for n in self.verified if n not in verified]
        if stale:
            lines.append(f"registered again (or unreadable) since they passed verify, so not attachable: {', '.join(stale)}")
        return "\n".join(lines)

    def state(self) -> dict:
        """Return what `restore` needs after an interruption: the host and the verdicts of the machines that passed."""
        return {"host": getattr(self.backend, "host_key", None), "verified": {name: verdict.to_dict() for name, verdict in self.verified.items()}}

    def restore(self, state: dict) -> None:
        """Mark again as verified the machines whose folders still hold exactly the bytes that passed, and install them.

        A verdict holds only for the host it was checked on (reader, head and silence are host checks): resumed on another
        host (another model, revision or dtype), nothing is restored and the machines must be verified again.
        """
        host = getattr(self.backend, "host_key", None)
        if state.get("host") != host:
            logger.warning("not restoring verified machines: they were verified on host %s, this is %s", state.get("host"), host)
            return
        for name, saved in (state.get("verified") or {}).items():
            try:
                m = mf.read_machine(self.machines_dir, name)
            except mf.MachineError:
                continue
            if not saved.get("passed") or m.fingerprint != saved.get("fingerprint"):
                continue
            mf.install(name, m.data, m.stack1, m.stack2)
            gates = [vf.Gate(g["name"], passed=g["passed"], detail=g["detail"], examples=list(g["examples"])) for g in saved["gates"]]
            self.verified[name] = vf.Verdict(name, m.fingerprint, gates, m)

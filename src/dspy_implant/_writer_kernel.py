"""The machine-building API inside the writer's kernel.

`dspy_implant.kernel.ImplantKernel` starts dspy-wsp's kernel, then runs `setup` in it. `setup` replaces dspy-wsp's
weight-edit API (there are no weight edits here) with:

* the micromachines HDL: `Net`, `Lin`, `lsum`, `compile_net`, `ReLUNet` (and the modules `hdl`, `micromachines`);
* the library: `SPECS` and `DESCRIPTION`;
* the host: `tok` (dspy-wsp's tokenizer, kept) and `embedding()`, a float32 copy of the host's input embedding matrix;
* `register_machine(name, spec, reference, cases)`: check a machine, compile it, compute the expected output of each
  case with the reference, and write its folder to `WORK/machines/<name>/`;
* `test_machine(name, cases)`: run a registered machine on texts or token ids, without the host, and compare it with its
  reference;
* `choose_machines(names, instructions=None)`: the writer's final choice, written to `WORK/choice.json`.

This module must not import DSPy: it runs in the writer's kernel.
"""

from __future__ import annotations

import contextlib
import json
import numbers
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dspy_implant import machine_files as mf

READY = "dspy-implant machine API ready"
# dspy-wsp's kernel API for weight edits: it does not apply to implants.
WSP_NAMES = ("NAMES", "SHAPES", "load", "load_original", "save_edit", "drop_edit", "edited", "PRACTICE")
SHOWN = 10  # rows a test report lists
CHOICE = "choice.json"  # the writer's final choice, in WORK


class TestReport(list):
    """The rows of one `test_machine` call: dicts with context, output, expected, ok and error. Its repr is a summary."""

    __test__ = False  # not a pytest test class

    def __init__(self, name: str, rows: list[dict[str, Any]], *, has_reference: bool) -> None:
        """Hold the rows of `test_machine(name, ...)`."""
        super().__init__(rows)
        self.name = name
        self.has_reference = has_reference

    @property
    def ok(self) -> bool:
        """Whether every case ran without error and matched the reference."""
        return all(r["ok"] for r in self)

    def __repr__(self) -> str:
        """Count the cases, then list the failing ones (or a few examples when all pass)."""
        errors = sum(r["error"] is not None for r in self)
        if self.has_reference:
            differ = sum(r["error"] is None and not r["ok"] for r in self)
            head = f"test_machine({self.name!r}): {len(self)} cases, {len(self) - differ - errors} match the reference, {differ} differ, {errors} errors"
        else:
            head = (f"test_machine({self.name!r}): {len(self)} cases, {errors} errors; no reference in memory (the kernel restarted "
                    "since it was registered): call test_machine(name) with no cases to compare with the saved cases, or register it again")
        bad = [r for r in self if not r["ok"]]
        lines = [head]
        for r in (bad or list(self))[:SHOWN]:
            line = f"  {r['context']!r} -> {r['output']!r}"
            if r["error"] is not None:
                line = f"  ERROR {line[2:]}: {r['error']}"
            elif not r["ok"]:
                line = f"  DIFFERS {line[2:]} (reference: {r['expected']!r})"
            lines.append(line)
        if len(bad or self) > SHOWN:
            lines.append(f"  ... {len(bad or self) - SHOWN} more")
        return "\n".join(lines)


class MachineAPI:
    """The writer's machine API, bound to a work folder and the host's tokenizer."""

    def __init__(self, tok: Any, work_dir: str | Path, *, load_embedding: Callable[[], Any] | None = None,
                 cells: list[str] | None = None) -> None:
        """Bind the API to `tok` and `work_dir`; `cells` is the list of kernel cells run so far (for source.py)."""
        self.tok = tok
        self.machines_dir = Path(work_dir) / "machines"
        self._load_embedding = load_embedding
        self.cells = cells if cells is not None else []
        self.references: dict[str, Callable[[str], str | None]] = {}
        self._loaded: set[str] = set()

    def embedding(self) -> Any:
        """Return a float32 copy of the host's input embedding matrix (vocabulary x hidden size)."""
        if self._load_embedding is None:
            msg = "the host's embedding matrix is not available in this kernel"
            raise RuntimeError(msg)
        return self._load_embedding()

    def _source(self, name: str, spec: Mapping[str, Any], reference: Callable) -> str:
        def label(fn: object) -> str:
            return getattr(fn, "__qualname__", None) or repr(fn)

        lines = [f"# Machine {name!r}: build = {label(spec['build'])}, reference = {label(reference)}.",
                 "# The writer's kernel cells up to its registration, in the order they ran.", ""]
        for i, cell in enumerate(self.cells, 1):
            lines += [f"# --- cell {i} ---", cell.rstrip(), ""]
        return "\n".join(lines)

    def _expectations(self, reference: Callable[[str], str | None], cases: object) -> list[dict[str, str]]:
        """Run the reference on each case context and return the cases.json rows (refuses a reference that fails)."""
        texts = [cases] if isinstance(cases, str) else list(cases) if isinstance(cases, Sequence) else None
        if texts is None or not all(isinstance(c, str) for c in texts):
            msg = "cases must be a list of context texts: the inputs the machine is checked on"
            raise mf.MachineError(msg)
        rows = []
        for context in texts:
            try:
                expected = reference(context)
            except Exception as e:
                msg = f"the reference raised {type(e).__name__}: {e} on the case {context!r:.200}"
                raise mf.MachineError(msg) from e
            if expected is not None and not isinstance(expected, str):
                msg = f"the reference must return a text ('' or None where the machine stays silent), not {expected!r:.100}"
                raise mf.MachineError(msg)
            rows.append({"context": context, "expected": expected or ""})
        return mf.check_cases(rows)

    def register_machine(self, name: str, spec: Mapping[str, Any], reference: Callable[[str], str | None],
                         cases: Sequence[str] = ()) -> None:
        """Check machine `name`, compile it with spec['build'](), and write its folder to WORK/machines/<name>/.

        `spec` holds build, syms, out, key, K, W, text and optionally description. `reference(context)` returns the text
        the machine should write after `context` ('' or None where it must stay silent). `cases` are the contexts the
        verifier checks the machine on: enumerated small inputs, random samples and near misses. Their expected outputs
        are computed here and saved in cases.json. Registering a name again replaces the machine.
        """
        mf.check_name(name)
        if not isinstance(spec, Mapping) or not callable(spec.get("build")):
            msg = "spec['build'] must be a function that returns the two compiled stacks: (compile_net(...), compile_net(...))"
            raise mf.MachineError(msg)
        if not callable(reference):
            msg = "reference must be a function: context text -> the text the machine writes ('' where it stays silent)"
            raise mf.MachineError(msg)
        data = mf.spec_data(spec)
        mf.token_ids(self.tok, data)
        rows = self._expectations(reference, cases)
        built = spec["build"]()
        if not isinstance(built, (list, tuple)) or len(built) != 2:  # noqa: PLR2004 (stack 1, stack 2)
            msg = "spec['build']() must return two compiled stacks: (compile_net(...), compile_net(...))"
            raise mf.MachineError(msg)
        stack1, stack2 = built
        mf.check_circuits(data, stack1, stack2)
        folder = mf.save_machine(self.machines_dir, name, data, stack1, stack2, self._source(name, spec, reference), rows)
        data, stack1, stack2 = mf.load_machine(self.machines_dir, name)  # test_machine runs exactly what the host will load
        mf.install(name, data, stack1, stack2)
        self._loaded.add(name)
        self.references[name] = reference
        s1, s2 = mf.circuit_stats(stack1), mf.circuit_stats(stack2)
        print(f"registered {name}: stack 1 has {s1['units']} ReLU units and {s1['nonzero_weights']} nonzero weights, "  # noqa: T201 (the writer reads it)
              f"stack 2 has {s2['units']} and {s2['nonzero_weights']}; files in {folder}")
        print(self._case_summary(name, rows))  # noqa: T201

    def _case_summary(self, name: str, rows: list[dict[str, str]]) -> str:
        firing = sum(bool(r["expected"]) for r in rows)
        line = f"cases: {len(rows)} ({firing} where it writes, {len(rows) - firing} where it stays silent)"
        if firing < mf.MIN_FIRING_CASES or len(rows) - firing < mf.MIN_SILENT_CASES:
            line += (f"; verification needs at least {mf.MIN_FIRING_CASES} where it writes and {mf.MIN_SILENT_CASES} where it stays "
                     "silent: pass more cases")
        if not rows:
            return line
        report = self.test_machine(name)
        if report.ok:
            return f"{line}; the machine matches all of them"
        return f"{line}\n{report!r}"

    def _ensure_loaded(self, name: str) -> Mapping[str, Any]:
        """Return the installed spec of machine `name`, rebuilding it from its folder if it was registered before a restart."""
        if name not in self._loaded:
            if name not in mf.machine_names(self.machines_dir):
                msg = f"there is no machine named {name!r}; register it with register_machine first"
                raise mf.MachineError(msg)
            data, stack1, stack2 = mf.load_machine(self.machines_dir, name)
            mf.install(name, data, stack1, stack2)
            self._loaded.add(name)
        return mf.SPECS[name]

    def test_machine(self, name: str, cases: str | Sequence[str | Sequence[int]] | None = None, max_steps: int = mf.DEFAULT_MAX_STEPS) -> TestReport:
        """Run machine `name` on each case without the host and compare its output with the reference.

        A case is a context text (tokenized with `tok`) or a list of token ids. The machine reads the context, then
        writes until it is silent; its output is the decoded text of the tokens it wrote. With no cases, it runs the
        cases saved at registration and compares with their saved expected outputs. Returns a TestReport.
        """
        sim = mf.Simulator(name, mf.token_ids(self.tok, self._ensure_loaded(name)))
        if cases is None:
            saved = mf.read_machine(self.machines_dir, name).cases
            items = [(c["context"], mf.encode(self.tok, c["context"]), c["expected"], None) for c in saved]
            return self._report(name, sim, items, max_steps, has_reference=True)
        reference = self.references.get(name)
        items = []
        for case in [cases] if isinstance(cases, str) else cases:
            if isinstance(case, str):
                context, ids = case, mf.encode(self.tok, case)
            elif isinstance(case, numbers.Integral):
                msg = f"a case is a text or a list of token ids, not the token id {case!r}; pass one token-id list as [[...]]"
                raise mf.MachineError(msg)
            else:
                ids = [int(t) for t in case]
                context = self.tok.decode(ids)
            expected, error = None, None
            if reference is not None:
                try:
                    expected = reference(context) or ""
                except Exception as e:  # noqa: BLE001 (the writer's reference: report it, do not stop the test)
                    error = f"the reference raised {type(e).__name__}: {e}"
            items.append((context, ids, expected, error))
        return self._report(name, sim, items, max_steps, has_reference=reference is not None)

    def _report(self, name: str, sim: mf.Simulator, items: list[tuple[str, list[int], str | None, str | None]], max_steps: int, *,
                has_reference: bool) -> TestReport:
        rows = []
        for context, ids, expected, reference_error in items:
            written, error = sim.run(ids, max_steps)
            error = error or reference_error
            output = self.tok.decode(written)
            ok = error is None and (expected is None or output == expected)
            rows.append({"context": context, "output": output, "expected": expected, "ok": ok, "error": error})
        return TestReport(name, rows, has_reference=has_reference)

    def choose_machines(self, names: Sequence[str], instructions: str | Mapping[str, str] | None = None) -> None:
        """Write the final choice to WORK/choice.json: the machines to keep, and the instructions that make the host trigger them.

        The host keeps only the chosen machines that passed verify and were not registered again since.
        """
        if isinstance(names, str) or not isinstance(names, Sequence) or not all(isinstance(n, str) for n in names):
            msg = "names must be a list of machine names (use [] to keep none)"
            raise mf.MachineError(msg)
        registered = mf.machine_names(self.machines_dir)
        unknown = [n for n in names if n not in registered]
        if unknown:
            msg = f"no registered machine named {unknown}; registered: {registered or 'none'}"
            raise mf.MachineError(msg)
        if instructions is not None and not isinstance(instructions, (str, Mapping)):
            msg = "instructions must be a text, a {predictor: text} dict, or None"
            raise mf.MachineError(msg)
        choice = {"machines": list(dict.fromkeys(names)), "instructions": dict(instructions) if isinstance(instructions, Mapping) else instructions}
        (self.machines_dir.parent / CHOICE).write_text(json.dumps(choice, indent=1))
        print(f"chosen: {choice['machines'] or 'no machines'}; the host keeps those that passed verify and were not registered again since")  # noqa: T201


def setup(ns: dict[str, Any], cfg: Mapping[str, Any], cells: list[str] | None = None) -> MachineAPI:
    """Turn dspy-wsp's kernel namespace `ns` into the machine-building one, and print READY.

    cfg["embedding"] names the host's embedding tensor in dspy-wsp's tensor index (None if it has none).
    """
    import micromachines
    from micromachines import DESCRIPTION, hdl

    # ReLUNet stores its weights as sparse CSR matrices; torch's "beta" warning would fill the writer's output.
    warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
    load_original = ns.get("load_original")
    for name in WSP_NAMES:
        ns.pop(name, None)
    work = Path(ns["WORK"])
    with contextlib.suppress(OSError):  # dspy-wsp's prelude makes it for weight edits
        (work / "edited").rmdir()
    embedding_name = cfg.get("embedding")
    load_embedding = (lambda: load_original(embedding_name)) if embedding_name and load_original else None
    api = MachineAPI(ns["tok"], work, load_embedding=load_embedding, cells=cells)
    ns.update(
        micromachines=micromachines, hdl=hdl, Net=hdl.Net, Lin=hdl.Lin, lsum=hdl.lsum, compile_net=hdl.compile_net, ReLUNet=hdl.ReLUNet,
        SPECS={k: v for k, v in mf.SPECS.items() if k in mf.LIBRARY}, DESCRIPTION=DESCRIPTION, MACHINES=str(api.machines_dir),
        embedding=api.embedding, register_machine=api.register_machine, test_machine=api.test_machine, choose_machines=api.choose_machines,
    )
    print(READY)  # noqa: T201 (the host waits for it)
    return api


def record_cells(cells: list[str], main: Any = None) -> None:
    """Append every cell the kernel runs from now on to `cells`, by wrapping the `_run` of dspy-wsp's kernel main module."""
    main = main if main is not None else sys.modules["__main__"]
    run = main._run  # noqa: SLF001 (dspy-wsp's kernel loop calls the module's _run for each cell)

    def _run(code: str, ns: dict[str, Any]) -> str:
        cells.append(code)
        return run(code, ns)

    main._run = _run  # noqa: SLF001

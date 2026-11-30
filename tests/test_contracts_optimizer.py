"""Contracts of ImplantOptimizer beyond the happy path (no model): GEPA's default budget, how pruning ranks and caps the
implants it keeps, what happens when the pass budget cannot even score the pool, how a model id becomes a backend,
and a manifest that never fails on package metadata."""

import importlib.metadata
import logging

import dspy
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events

from dspy_implant import ImplantBackend, ImplantOptimizer
from dspy_implant import optimizer as optimizer_mod
from dspy_implant.backend import ImplantCall, ImplantWrite

from fakes import FakeBackend, fake_writer, sums
from test_backend import KW
from tiny import make_tiny_model

POOL = ("calc_s4", "sum_fn")
WORTH = {"calc_s4": 0.6, "sum_fn": 0.4}  # what each attached implant adds to the score


class PoolEngine:
    """Every attached pool machine 'fires' and names itself in the answer; the metric credits each named machine."""

    def __init__(self, backend):
        self.backend = backend

    def complete(self, request):
        fired = [m for m in POOL if m in self.backend.implants]
        writes = tuple(ImplantWrite(i, m, "1", 0, "1") for i, m in enumerate(fired))
        text = f"[[ ## answer ## ]]\n{' '.join(fired) or 'none'}\n\n[[ ## completed ## ]]"
        self.backend._record(ImplantCall(prompt="p", completion=text, finish_reason="stop", input_tokens=1, output_tokens=1, writes=writes))
        return Response(id=None, model="pool", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


class PoolBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self._lm = dspy.LM("fake/pool", engine=PoolEngine(self), cache=False)


def credit(example, pred):
    return sum(w for m, w in WORTH.items() if m in str(pred.answer))


def compile_with(tmp_path, backend, **kw):
    writer, _ = fake_writer("Answer.")
    compile_kwargs = kw.pop("compile_kwargs", {})
    kw.setdefault("gepa_kwargs", {"max_metric_calls": 20, "reflection_minibatch_size": 2})
    opt = ImplantOptimizer(kw.pop("metric", credit), writer_lm=writer, student_model=backend, machines=list(POOL), holdout=4,
                           run_dir=tmp_path / "run", **kw)
    return opt.compile(dspy.Predict("question -> answer"), trainset=sums(8), valset=sums(4, start=100), **compile_kwargs)


def test_pruning_keeps_at_most_max_implants_ranked_by_contribution(tmp_path):
    compiled = compile_with(tmp_path, PoolBackend(), max_implants=1, max_passes=4)
    pr = compiled.implant_report["pruning"]
    assert pr["contributions"] == {"calc_s4": 0.6, "sum_fn": 0.4}
    assert compiled.implants == ("calc_s4",)  # the larger contribution wins the single slot
    assert pr["dropped"] == {"sum_fn": "beyond max_implants=1"}
    assert compiled.implant_report["budget"]["passes_used"] == 4  # baseline, pool, two ablations; no pass left for arms


def test_when_no_pass_is_left_for_the_pool_no_implant_is_kept(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="dspy_implant.optimizer"):
        compiled = compile_with(tmp_path, PoolBackend(), max_passes=1, compile_kwargs={"teacher": dspy.Predict("question -> answer")})
    rep = compiled.implant_report
    assert compiled.implants == ()
    assert rep["implants"] == []
    assert "no pass left" in rep["pruning"]["note"]
    assert [p["label"] for p in rep["passes"]] == ["baseline"]
    assert rep["final_check"]["paired"]["gain"] == 0.0  # the final check is free and still runs: same program both sides
    assert any("ignores `teacher`" in r.getMessage() for r in caplog.records)


def test_gepa_gets_about_four_passes_over_the_data_by_default(tmp_path):
    compiled = compile_with(tmp_path, FakeBackend(concurrency=2), metric=lambda ex, pred: 0.0, max_passes=3, gepa_kwargs={"reflection_minibatch_size": 2})
    gepa = compiled.implant_report["gepa"]
    assert gepa["budget"] == {"max_metric_calls": 4 * (4 + 4)}  # 4 practice + 4 holdout items
    assert gepa["metric_calls_used"] <= 4 * 8 + 4  # GEPA may finish the evaluation it started


def test_a_model_id_becomes_one_greedy_batched_backend(tmp_path):
    tiny = make_tiny_model(tmp_path / "tiny")
    opt = ImplantOptimizer(credit, student_model=str(tiny), backend_kwargs={"device": "cpu", "dtype": "float32", "max_tokens": 7, "cache_dir": False})
    backend = opt.backend
    assert isinstance(backend, ImplantBackend)
    assert backend is opt.backend
    assert backend.temperature == 0.0
    assert backend.batch_size == 8
    assert backend.max_tokens == 7
    overridden = ImplantOptimizer(credit, student_model=str(tiny), backend_kwargs={**KW, "batch_size": 2}).backend
    assert overridden.batch_size == 2  # explicit backend_kwargs win over the defaults


def test_the_manifest_survives_missing_package_metadata(monkeypatch):
    installed = {name: importlib.metadata.version(name) for name in ("dspy", "torch")}

    def version(name):
        if name == "gepa":
            raise importlib.metadata.PackageNotFoundError(name)
        return installed.get(name, "1.0")

    def no_distribution(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(importlib.metadata, "distribution", no_distribution)
    versions = optimizer_mod._versions()
    assert versions["gepa"] is None
    assert versions["dspy"] == installed["dspy"]
    assert versions["torch"] == installed["torch"]
    assert "micromachines_commit" not in versions  # the git commit is best effort

"""The machine API inside the writer's kernel (dspy_implant._writer_kernel), run in-process on the tiny tokenizer."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from toy_machines import COPY_SPEC, copy_ref

from dspy_implant import _writer_kernel as wk
from dspy_implant import machine_files as mf

from tiny import make_tiny_model


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(make_tiny_model(tmp_path_factory.mktemp("tiny") / "model"))


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


@pytest.fixture
def api(tok, tmp_path):
    return wk.MachineAPI(tok, tmp_path / "work", cells=["x = 1", "def build(): ..."])


def test_register_machine_writes_the_folder_and_says_so(api, tmp_path, capsys):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    folder = tmp_path / "work" / "machines" / "copy"
    assert sorted(p.name for p in folder.iterdir()) == ["cases.json", "circuit.npz", "source.py", "spec.json"]
    assert json.loads((folder / "spec.json").read_text())["out"] == ["OA", "OB", "END"]
    assert capsys.readouterr().out.startswith("registered copy: stack 1 has 1 ReLU units and 2 nonzero weights, stack 2 has 4")
    assert "copy" in mf.SPECS


def test_the_registered_machine_is_the_one_on_disk(api, tmp_path):
    """test_machine must test what the host will load: the saved float32 arrays, not the objects build() returned."""

    def build64():
        return tuple({**c, "layers": [(i, w.astype(np.float64), b) for i, w, b in c["layers"]]} for c in COPY_SPEC["build"]())

    api.register_machine("copy", {**COPY_SPEC, "build": build64}, copy_ref)
    _, *on_disk = mf.load_machine(tmp_path / "work" / "machines", "copy")
    installed = mf.SPECS["copy"]["build"]()
    for got, want in zip(installed, on_disk, strict=True):
        for g, w in zip([*got["layers"], got["out"]], [*want["layers"], want["out"]], strict=True):
            for a, b in zip(g, w, strict=True):
                assert a.dtype == b.dtype
                np.testing.assert_array_equal(a, b)
    assert api.test_machine("copy", ["a x", "c x"]).ok


def test_source_py_holds_the_kernel_cells_in_order(api, tmp_path):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    source = (tmp_path / "work" / "machines" / "copy" / "source.py").read_text()
    assert source.startswith("# Machine 'copy': build = copy_machine.<locals>.build, reference = copy_machine.<locals>.reference.\n")
    assert source.index("# --- cell 1 ---\nx = 1\n") < source.index("# --- cell 2 ---\ndef build(): ...\n")


def test_source_py_labels_callables_without_a_name(api, tmp_path):
    class Ref:
        def __call__(self, context):
            return ""

        def __repr__(self):
            return "<ref>"

    ref = Ref()
    api.register_machine("copy", COPY_SPEC, ref)
    assert "reference = <ref>." in (tmp_path / "work" / "machines" / "copy" / "source.py").read_text()


@pytest.mark.parametrize(("spec", "reference", "message"), [
    ({**COPY_SPEC, "build": None}, copy_ref, "spec\\['build'\\] must be a function"),
    ("spec", copy_ref, "spec\\['build'\\] must be a function"),
    (COPY_SPEC, "ref", "reference must be a function"),
    ({**COPY_SPEC, "build": lambda: (1, 2, 3)}, copy_ref, "must return two compiled stacks"),
    ({**COPY_SPEC, "build": lambda: "ab"}, copy_ref, "must return two compiled stacks"),
    ({**COPY_SPEC, "key": "Z"}, copy_ref, "must be one of spec\\['syms'\\]"),
    ({**COPY_SPEC, "text": {**COPY_SPEC["text"], "A": "a b"}}, copy_ref, "'a b' is 2 tokens"),
    ({**COPY_SPEC, "build": lambda: (COPY_SPEC["build"]()[1], COPY_SPEC["build"]()[1])}, copy_ref, "stack 1 reads 10 inputs"),
])
def test_register_machine_refuses_bad_machines_and_writes_nothing(api, tmp_path, spec, reference, message):
    with pytest.raises(mf.MachineError, match=message):
        api.register_machine("copy", spec, reference)
    assert not (tmp_path / "work" / "machines" / "copy").exists()
    assert "copy" not in mf.SPECS


def test_register_machine_refuses_library_names(api):
    with pytest.raises(mf.MachineError, match="library machine"):
        api.register_machine("calc_s4", COPY_SPEC, copy_ref)


def test_test_machine_compares_each_case_with_the_reference(api):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    report = api.test_machine("copy", ["a x", "b x", "c x", "a x a"])
    assert [(r["context"], r["output"], r["expected"], r["ok"]) for r in report] == [
        ("a x", "a z", "a z", True), ("b x", "b z", "b z", True), ("c x", "", "", True), ("a x a", "z", "", False)]
    assert not report.ok
    assert repr(report) == ("test_machine('copy'): 4 cases, 3 match the reference, 1 differ, 0 errors\n"
                            "  DIFFERS 'a x a' -> 'z' (reference: '')")


def test_test_machine_takes_a_single_text_or_token_ids(api, tok):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    report = api.test_machine("copy", "b x")
    assert report.ok
    assert repr(report) == "test_machine('copy'): 1 cases, 1 match the reference, 0 differ, 0 errors\n  'b x' -> 'b z'"
    ids = mf.encode(tok, "a x")
    assert api.test_machine("copy", [ids])[0] == {"context": "a x", "output": "a z", "expected": "a z", "ok": True, "error": None}
    with pytest.raises(mf.MachineError, match=r"not the token id 3; pass one token-id list as \[\[\.\.\.\]\]"):
        api.test_machine("copy", ids)


def test_test_machine_reports_a_reference_that_raises(api):
    def bad(context):
        raise KeyError(context)

    api.register_machine("copy", COPY_SPEC, bad)
    report = api.test_machine("copy", ["a x"])
    assert report[0]["error"] == "the reference raised KeyError: 'a x'"
    assert repr(report).endswith("0 differ, 1 errors\n  ERROR 'a x' -> 'a z': the reference raised KeyError: 'a x'")


def test_test_machine_treats_a_none_reference_as_silence(api):
    api.register_machine("copy", COPY_SPEC, lambda context: None)
    assert [r["ok"] for r in api.test_machine("copy", ["c x", "a x"])] == [True, False]


def test_test_machine_lists_at_most_ten_rows(api):
    api.register_machine("copy", COPY_SPEC, lambda context: "q")
    lines = repr(api.test_machine("copy", ["a x"] * 12)).splitlines()
    assert lines[0].endswith("0 match the reference, 12 differ, 0 errors")
    assert len(lines) == 1 + wk.SHOWN + 1
    assert lines[-1] == "  ... 2 more"


def test_test_machine_after_a_restart_rebuilds_the_machine_from_its_folder(api, tok, tmp_path):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    del mf.SPECS["copy"]  # a new kernel process: nothing is installed and no reference is in memory
    again = wk.MachineAPI(tok, tmp_path / "work")
    report = again.test_machine("copy", ["a x"])
    assert [(r["output"], r["expected"], r["ok"]) for r in report] == [("a z", None, True)]
    assert repr(report) == ("test_machine('copy'): 1 cases, 0 errors; no reference in memory (the kernel restarted since it was "
                            "registered): call test_machine(name) with no cases to compare with the saved cases, or register it again\n"
                            "  'a x' -> 'a z'")


def test_test_machine_refuses_an_unknown_machine(api):
    with pytest.raises(mf.MachineError, match="no machine named 'copy'; register it"):
        api.test_machine("copy", ["a x"])


def test_embedding_returns_the_host_matrix_or_says_it_is_missing(tok, tmp_path):
    assert wk.MachineAPI(tok, tmp_path, load_embedding=lambda: "E").embedding() == "E"
    with pytest.raises(RuntimeError, match="not available"):
        wk.MachineAPI(tok, tmp_path).embedding()


def wsp_namespace(tok, work):
    work.mkdir(parents=True, exist_ok=True)
    (work / "edited").mkdir()
    names = {n: object() for n in wk.WSP_NAMES}
    loaded = []

    def load_original(name):
        loaded.append(name)
        return f"tensor {name}"

    return {**names, "load_original": load_original, "tok": tok, "WORK": str(work), "MODEL": "/model"}, loaded


def test_setup_swaps_the_weight_edit_api_for_the_machine_api(tok, tmp_path, capsys):
    ns, loaded = wsp_namespace(tok, tmp_path / "work")
    api = wk.setup(ns, {"embedding": "model.embed_tokens.weight"})
    assert capsys.readouterr().out == wk.READY + "\n"
    assert not set(wk.WSP_NAMES) & set(ns)
    assert not (tmp_path / "work" / "edited").exists()
    for name in ("Net", "Lin", "lsum", "compile_net", "ReLUNet", "hdl", "micromachines", "SPECS", "DESCRIPTION", "MACHINES",
                 "embedding", "register_machine", "test_machine", "tok", "MODEL"):
        assert name in ns
    assert ns["MACHINES"] == str(tmp_path / "work" / "machines")
    assert ns["embedding"]() == "tensor model.embed_tokens.weight"
    assert loaded == ["model.embed_tokens.weight"]
    assert ns["register_machine"].__self__ is api


def test_setup_lists_only_library_machines_in_specs(tok, tmp_path):
    mf.install("copy", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"]())
    ns, _ = wsp_namespace(tok, tmp_path / "work")
    wk.setup(ns, {"embedding": None})
    assert "copy" not in ns["SPECS"]
    assert set(ns["SPECS"]) == mf.LIBRARY
    with pytest.raises(RuntimeError, match="not available"):
        ns["embedding"]()


def test_setup_keeps_a_non_empty_edited_folder(tok, tmp_path):
    ns, _ = wsp_namespace(tok, tmp_path / "work")
    (tmp_path / "work" / "edited" / "w.npy").write_bytes(b"")
    wk.setup(ns, {})
    assert (tmp_path / "work" / "edited" / "w.npy").exists()


def test_record_cells_appends_every_cell_the_kernel_runs():
    ran = []
    main = SimpleNamespace(_run=lambda code, ns: ran.append(code) or f"ran {code}")
    cells = []
    wk.record_cells(cells, main)
    assert main._run("x = 1", {}) == "ran x = 1"
    assert main._run("y = 2", {}) == "ran y = 2"
    assert cells == ran == ["x = 1", "y = 2"]


# --- cases ---------------------------------------------------------------------------------------------------------
CASES = ["a x", "b x", "c a x", "c x", "x", "a"]


def test_register_machine_saves_the_cases_with_the_reference_outputs(api, tmp_path, capsys):
    api.register_machine("copy", COPY_SPEC, copy_ref, CASES)
    saved = json.loads((tmp_path / "work" / "machines" / "copy" / "cases.json").read_text())
    assert saved == [{"context": "a x", "expected": "a z"}, {"context": "b x", "expected": "b z"}, {"context": "c a x", "expected": "a z"},
                     {"context": "c x", "expected": ""}, {"context": "x", "expected": ""}, {"context": "a", "expected": ""}]
    out = capsys.readouterr().out.splitlines()
    assert out[1] == ("cases: 6 (3 where it writes, 3 where it stays silent); verification needs at least 20 where it writes and 10 "
                      "where it stays silent: pass more cases; the machine matches all of them")


def test_register_machine_with_enough_cases_does_not_ask_for_more(api, capsys, monkeypatch):
    monkeypatch.setattr(mf, "MIN_FIRING_CASES", 3)
    monkeypatch.setattr(mf, "MIN_SILENT_CASES", 3)
    api.register_machine("copy", COPY_SPEC, copy_ref, CASES)
    assert capsys.readouterr().out.splitlines()[1] == "cases: 6 (3 where it writes, 3 where it stays silent); the machine matches all of them"


def test_register_machine_shows_the_cases_the_machine_gets_wrong(api, capsys):
    api.register_machine("copy", COPY_SPEC, copy_ref, ["a x", "a x a"])
    out = capsys.readouterr().out.splitlines()
    assert out[2:] == ["test_machine('copy'): 2 cases, 1 match the reference, 1 differ, 0 errors", "  DIFFERS 'a x a' -> 'z' (reference: '')"]


def test_register_machine_without_cases_says_nothing_about_matches(api, capsys):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    assert capsys.readouterr().out.splitlines()[1].startswith("cases: 0 (0 where it writes, 0 where it stays silent); verification needs")


def test_register_machine_takes_a_single_case_text(api, tmp_path):
    api.register_machine("copy", COPY_SPEC, copy_ref, "a x")
    assert json.loads((tmp_path / "work" / "machines" / "copy" / "cases.json").read_text()) == [{"context": "a x", "expected": "a z"}]


@pytest.mark.parametrize(("reference", "cases", "message"), [
    (copy_ref, [1, 2], "cases must be a list of context texts"),
    (copy_ref, 3, "cases must be a list of context texts"),
    (lambda c: {}[c], ["a x"], "the reference raised KeyError: 'a x' on the case 'a x'"),
    (lambda c: 7, ["a x"], "the reference must return a text"),
])
def test_register_machine_refuses_bad_cases_and_writes_nothing(api, tmp_path, reference, cases, message):
    with pytest.raises(mf.MachineError, match=message):
        api.register_machine("copy", COPY_SPEC, reference, cases)
    assert not (tmp_path / "work" / "machines" / "copy").exists()


def test_test_machine_with_no_cases_compares_with_the_saved_cases_even_after_a_restart(api, tok, tmp_path):
    api.register_machine("copy", COPY_SPEC, lambda c: "a z" if c == "a x" else "", ["a x", "a x a", "c x"])
    del mf.SPECS["copy"]
    again = wk.MachineAPI(tok, tmp_path / "work")
    report = again.test_machine("copy")
    assert [(r["context"], r["output"], r["expected"], r["ok"]) for r in report] == [
        ("a x", "a z", "a z", True), ("a x a", "z", "", False), ("c x", "", "", True)]
    assert report.has_reference


# --- the final choice ------------------------------------------------------------------------------------------------
def test_choose_machines_writes_the_choice(api, tmp_path, capsys):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    capsys.readouterr()
    api.choose_machines(["copy", "copy"], instructions="Write the letter, then x.")
    assert json.loads((tmp_path / "work" / wk.CHOICE).read_text()) == {"machines": ["copy"], "instructions": "Write the letter, then x."}
    assert capsys.readouterr().out == "chosen: ['copy']; the host keeps those that passed verify and were not registered again since\n"
    api.choose_machines([], instructions={"predict": "Be brief."})
    assert json.loads((tmp_path / "work" / wk.CHOICE).read_text()) == {"machines": [], "instructions": {"predict": "Be brief."}}
    assert capsys.readouterr().out.startswith("chosen: no machines;")


@pytest.mark.parametrize(("names", "instructions", "message"), [
    ("copy", None, "names must be a list"),
    ([3], None, "names must be a list"),
    (["absent"], None, r"no registered machine named \['absent'\]"),
    (["copy"], 7, "instructions must be a text"),
])
def test_choose_machines_refuses_bad_choices(api, tmp_path, names, instructions, message):
    api.register_machine("copy", COPY_SPEC, copy_ref)
    with pytest.raises(mf.MachineError, match=message):
        api.choose_machines(names, instructions)
    assert not (tmp_path / "work" / wk.CHOICE).exists()


def test_setup_exposes_choose_machines(tok, tmp_path):
    ns, _ = wsp_namespace(tok, tmp_path / "work")
    api = wk.setup(ns, {})
    assert ns["choose_machines"].__self__ is api

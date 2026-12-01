"""Writer-built machine folders (spec.json, circuit.npz, source.py) and running a machine without the host."""

import json
import os
import re

import numpy as np
import pytest
from micromachines.hdl import Net, compile_net
from toy_machines import COPY_SPEC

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


def data():
    return mf.spec_data(COPY_SPEC)


def build_copy():
    return COPY_SPEC["build"]()


def ids_of(tok, text):
    return mf.encode(tok, text)


def test_spec_data_keeps_the_fields_as_plain_data():
    d = data()
    assert d == {"syms": ["A", "B", "EQ"], "out": ["OA", "OB", "END"], "key": "EQ", "K": 3, "W": 4,
                 "text": {"A": "a", "B": "b", "EQ": "x", "OA": "a", "OB": "b", "END": "z"},
                 "description": "copies the letter before x, then writes z"}
    json.dumps(d)


def test_spec_data_keeps_alternative_tokens_as_a_list():
    spec = {**COPY_SPEC, "text": {**COPY_SPEC["text"], "EQ": ("x", "z")}}
    assert mf.spec_data(spec)["text"]["EQ"] == ["x", "z"]
    assert mf.spec_data({k: v for k, v in COPY_SPEC.items() if k != "description"})["description"] == ""


@pytest.mark.parametrize(("change", "message"), [
    ({"K": None}, "missing K"),
    ({"k": 3}, "unknown fields ['k']"),
    ({"syms": "ABE"}, "non-empty list of symbol names"),
    ({"syms": []}, "non-empty list of symbol names"),
    ({"syms": ["A", "A", "EQ"]}, "names a symbol twice"),
    ({"out": ["OA", 3]}, "non-empty strings"),
    ({"key": "C"}, "must be one of spec['syms']"),
    ({"K": True}, "integer from 1 to 4096"),
    ({"W": 0}, "integer from 1 to 4096"),
    ({"K": 5000}, "integer from 1 to 4096"),
    ({"text": ["a"]}, "spec['text'] must be a dict"),
    ({"text": {**COPY_SPEC["text"], "Q": "q"}}, "neither in syms nor in out"),
    ({"text": {k: v for k, v in COPY_SPEC["text"].items() if k != "OA"}}, "gives no token for ['OA']"),
    ({"text": {**COPY_SPEC["text"], "A": []}}, "text['A'] must be a non-empty string"),
    ({"text": {**COPY_SPEC["text"], "A": ""}}, "text['A'] must be a non-empty string"),
    ({"text": {**COPY_SPEC["text"], "A": 7}}, "text['A'] must be a non-empty string"),
    ({"description": 3}, "description'] must be a string"),
])
def test_spec_data_refuses_bad_specs(change, message):
    spec = {**COPY_SPEC, **change}
    spec = {k: v for k, v in spec.items() if v is not None}
    with pytest.raises(mf.MachineError, match=re.escape(message)):
        mf.spec_data(spec)


def test_spec_data_refuses_a_non_dict():
    with pytest.raises(mf.MachineError, match="must be a dict"):
        mf.spec_data(["syms"])


@pytest.mark.parametrize("name", ["", "Copy", "1copy", "copy-x", "a" * 41, 3])
def test_check_name_refuses_bad_names(name):
    with pytest.raises(mf.MachineError, match="lowercase letters"):
        mf.check_name(name)


def test_check_name_refuses_library_machines():
    assert mf.check_name("copy_2") == "copy_2"
    with pytest.raises(mf.MachineError, match="library machine"):
        mf.check_name("calc_s4")


def test_token_ids_maps_each_symbol_to_one_token_per_alternative(tok):
    ids = mf.token_ids(tok, mf.spec_data({**COPY_SPEC, "text": {**COPY_SPEC["text"], "EQ": ["x", "z"]}}))
    assert ids["A"] == ids_of(tok, "a")
    assert ids["EQ"] == ids_of(tok, "x") + ids_of(tok, "z")


def test_token_ids_refuses_text_of_several_tokens(tok):
    with pytest.raises(mf.MachineError, match=r"text\['A'\]: 'a b' is 2 tokens"):
        mf.token_ids(tok, mf.spec_data({**COPY_SPEC, "text": {**COPY_SPEC["text"], "A": "a b"}}))


def test_encode_also_takes_a_tokenizers_tokenizer(tok, tmp_path_factory):
    from tokenizers import Tokenizer

    raw = Tokenizer.from_str(tok.backend_tokenizer.to_str())
    assert mf.encode(raw, "a x") == mf.encode(tok, "a x") == ids_of(tok, "a x")


# --- circuits ----------------------------------------------------------------------------------------------------
def test_check_circuits_accepts_the_toy_machine():
    mf.check_circuits(data(), *build_copy())


def bad_stack2(change):
    _, stack2 = build_copy()
    return {**stack2, **change}


@pytest.mark.parametrize(("stack2", "message"), [
    ("nope", "must be the dict compile_net returns"),
    (bad_stack2({"n_in": 5}), "stack 2 reads 5 inputs; it must read 10"),
    (bad_stack2({"n_units": 99}), "n_units is 99"),
    (bad_stack2({"layers": [(np.array([0]), np.ones((1, 1), np.float32))]}), "layer 0 must be"),
    (bad_stack2({"layers": [(np.array([0, 99]), np.ones((1, 2), np.float32), np.zeros(1, np.float32))], "n_units": 1}), "wires in 0..9"),
    (bad_stack2({"layers": [(np.array([0.5]), np.ones((1, 1), np.float32), np.zeros(1, np.float32))], "n_units": 1}), "integer array"),
    (bad_stack2({"layers": [(np.array([0]), np.ones((2, 1), np.float32), np.zeros(1, np.float32))], "n_units": 1}), "W has shape"),
    (bad_stack2({"layers": [(np.array([0]), np.full((1, 1), np.nan, np.float32), np.zeros(1, np.float32))], "n_units": 1}), "finite"),
])
def test_check_circuits_refuses_bad_stacks(stack2, message):
    stack1, _ = build_copy()
    with pytest.raises(mf.MachineError, match=message):
        mf.check_circuits(data(), stack1, stack2)


def test_check_circuits_refuses_the_wrong_number_of_outputs():
    stack1, _ = build_copy()
    net = Net(3 * 3 + 1)
    with pytest.raises(mf.MachineError, match="stack 2 writes 1 values; the spec has 3 output symbols"):
        mf.check_circuits(data(), stack1, compile_net(net, [net.relu(net.inp(0))]))


def test_check_circuits_refuses_a_stack1_with_the_wrong_input():
    net = Net(4)
    with pytest.raises(mf.MachineError, match="stack 1 reads 4 inputs; it must read 9"):
        mf.check_circuits(data(), compile_net(net, [net.relu(net.inp(0))]), build_copy()[1])


def test_circuit_stats_counts_units_layers_and_nonzero_weights():
    stack1, stack2 = build_copy()
    assert mf.circuit_stats(stack1) == {"units": 1, "layers": 1, "nonzero_weights": 2}
    assert mf.circuit_stats(stack2)["units"] == 4


# --- folders -----------------------------------------------------------------------------------------------------
def saved(tmp_path, name="copy", source="# the source\n"):
    folder = mf.save_machine(tmp_path / "machines", name, data(), *build_copy(), source)
    return tmp_path / "machines", folder


def test_save_then_load_round_trips_the_machine(tmp_path):
    machines, folder = saved(tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == ["circuit.npz", "source.py", "spec.json"]
    spec = json.loads((folder / "spec.json").read_text())
    assert spec["name"] == "copy"
    assert spec["stats"]["stack1"] == {"units": 1, "layers": 1, "nonzero_weights": 2}
    assert (folder / "source.py").read_text() == "# the source\n"
    d, stack1, stack2 = mf.load_machine(machines, "copy")
    assert d == data()
    for got, want in ((stack1, build_copy()[0]), (stack2, build_copy()[1])):
        assert (got["n_in"], got["n_units"], len(got["layers"])) == (want["n_in"], want["n_units"], len(want["layers"]))
        for g, w in zip([*got["layers"], got["out"]], [*want["layers"], want["out"]], strict=True):
            for a, b in zip(g, w, strict=True):
                np.testing.assert_array_equal(a, b)


def test_saving_again_replaces_the_machine(tmp_path):
    saved(tmp_path, source="old")
    _machines, folder = saved(tmp_path, source="new")
    assert (folder / "source.py").read_text() == "new"
    assert sorted(p.name for p in folder.iterdir()) == ["circuit.npz", "source.py", "spec.json"]


def test_machine_names_lists_only_real_machine_folders(tmp_path):
    machines, _ = saved(tmp_path)
    saved(tmp_path, name="other")
    (machines / "notes.txt").write_text("x")
    (machines / "calc_s4").mkdir()
    (machines / "Bad").mkdir()
    (machines / "linked").symlink_to(machines / "copy")
    assert mf.machine_names(machines) == ["copy", "other"]
    assert mf.machine_names(tmp_path / "absent") == []


def test_load_refuses_a_linked_machine_folder(tmp_path):
    machines, _ = saved(tmp_path)
    (machines / "linked").symlink_to(machines / "copy")
    with pytest.raises(mf.MachineError, match="is a link"):
        mf.load_machine(machines, "linked")


def test_load_refuses_a_linked_machines_folder(tmp_path):
    machines, _ = saved(tmp_path)
    (tmp_path / "elsewhere").symlink_to(machines)
    with pytest.raises(mf.MachineError, match="is a link"):
        mf.load_machine(tmp_path / "elsewhere", "copy")


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_load_refuses_linked_files(tmp_path, link):
    machines, folder = saved(tmp_path)
    outside = tmp_path / "outside.json"
    (folder / "spec.json").rename(outside)
    if link == "symlink":
        (folder / "spec.json").symlink_to(outside)
    else:
        os.link(outside, folder / "spec.json")
    with pytest.raises(mf.MachineError, match=r"spec.json is missing, or is a link"):
        mf.load_machine(machines, "copy")


def test_load_refuses_a_missing_machine_or_file(tmp_path):
    machines, folder = saved(tmp_path)
    with pytest.raises(mf.MachineError, match="no machine named 'other'"):
        mf.load_machine(machines, "other")
    (folder / "circuit.npz").unlink()
    with pytest.raises(mf.MachineError, match=r"circuit\.npz is missing"):
        mf.load_machine(machines, "copy")


@pytest.mark.parametrize(("content", "message"), [
    ("{not json", "not valid JSON"),
    ('["copy"]', "does not describe machine 'copy'"),
    ('{"name": "other"}', "does not describe machine 'copy'"),
    ('{"name": "copy", "syms": ["A"]}', "missing out"),
])
def test_load_checks_spec_json(tmp_path, content, message):
    machines, folder = saved(tmp_path)
    (folder / "spec.json").write_text(content)
    with pytest.raises(mf.MachineError, match=message):
        mf.load_machine(machines, "copy")


def test_load_refuses_pickled_arrays(tmp_path):
    machines, folder = saved(tmp_path)
    with np.load(folder / "circuit.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    arrays["stack1.n_in"] = np.array([{"evil": 1}], dtype=object)
    np.savez(folder / "circuit.npz", **arrays)
    with pytest.raises(mf.MachineError, match="cannot be read as plain arrays"):
        mf.load_machine(machines, "copy")


def test_load_refuses_missing_arrays_and_circuits_that_do_not_fit(tmp_path):
    machines, folder = saved(tmp_path)
    with np.load(folder / "circuit.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    np.savez(folder / "circuit.npz", **{k: v for k, v in arrays.items() if k != "stack2.out.W"})
    with pytest.raises(mf.MachineError, match=r"circuit\.npz is missing stack2\.out\.W"):
        mf.load_machine(machines, "copy")
    np.savez(folder / "circuit.npz", **{**arrays, "stack2.n_in": np.asarray(4)})
    with pytest.raises(mf.MachineError, match="stack 2 reads 4 inputs"):
        mf.load_machine(machines, "copy")


@pytest.mark.parametrize(("key", "value", "message"), [
    ("stack2.out.W", lambda a: np.full(a.shape, "1"), r"must be real numbers \(they are <U1"),
    ("stack1.0.W", lambda a: a.astype(bool), "must be real numbers"),
    ("stack1.0.b", lambda a: a.astype(complex), "must be real numbers"),
    ("stack1.n_layers", lambda a: np.array([1, 2]), "stack1.n_layers must be one non-negative integer"),
    ("stack1.n_in", lambda a: np.array(9.7), "stack1.n_in must be one non-negative integer"),
    ("stack2.n_units", lambda a: np.array(-1), "stack2.n_units must be one non-negative integer"),
])
def test_load_turns_any_tampered_array_into_a_machine_error(tmp_path, key, value, message):
    """The writer can write circuit.npz itself from the sandbox: whatever is in it, the host gets a MachineError."""
    machines, folder = saved(tmp_path)
    with np.load(folder / "circuit.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    np.savez(folder / "circuit.npz", **{**arrays, key: value(arrays[key])})
    with pytest.raises(mf.MachineError, match=message):
        mf.load_machine(machines, "copy")


def test_save_refuses_a_linked_machine_folder(tmp_path):
    (tmp_path / "machines").mkdir()
    (tmp_path / "target").mkdir()
    (tmp_path / "machines" / "copy").symlink_to(tmp_path / "target")
    with pytest.raises(mf.MachineError, match="is a link"):
        saved(tmp_path)
    assert list((tmp_path / "target").iterdir()) == []


# --- running a machine -------------------------------------------------------------------------------------------
def simulator(tok, spec=COPY_SPEC, name="copy"):
    d = mf.spec_data(spec)
    mf.install(name, d, *spec["build"]())
    return mf.Simulator(name, mf.token_ids(tok, d))


def test_install_adds_the_machine_to_micromachines_specs():
    mf.install("copy", data(), *build_copy())
    assert mf.SPECS["copy"]["build"]()[0]["n_units"] == 1
    assert mf.SPECS["copy"]["key"] == "EQ"


def test_install_keeps_alternative_tokens_as_a_tuple():
    d = mf.spec_data({**COPY_SPEC, "text": {**COPY_SPEC["text"], "EQ": ["x", "z"]}})
    mf.install("copy", d, *build_copy())
    assert mf.SPECS["copy"]["text"]["EQ"] == ("x", "z")


@pytest.mark.parametrize(("context", "written"), [("a x", "a z"), ("b x", "b z"), ("c a x", "a z"), ("c x", ""), ("a", ""), ("a x a", "z")])
def test_simulator_runs_the_machine_until_it_is_silent(tok, context, written):
    out, error = simulator(tok).run(ids_of(tok, context))
    assert error is None
    assert tok.decode(out) == written


def test_simulator_on_an_empty_context_writes_nothing(tok):
    assert simulator(tok).run([]) == ([], None)


def stack2_machine(outputs):
    """A machine whose stack 2 computes `outputs(net, flag)` (flag(offset, sym) reads the window)."""
    si = {s: i for i, s in enumerate(COPY_SPEC["syms"])}
    ns = len(si)

    def build():
        n1 = Net(3 * ns)
        n2 = Net(3 * ns + 1)
        return compile_net(n1, [n1.relu(n1.inp(0))]), compile_net(n2, outputs(n2, lambda o, s: n2.inp(o * ns + si[s])))

    return {**COPY_SPEC, "build": build}


@pytest.mark.parametrize(("outputs", "message"), [
    (lambda n, f: [n.relu(f(0, "EQ")), n.relu(f(0, "EQ")), n.relu(f(0, "B"))], r"not one-hot: \{'OA': 1.0, 'OB': 1.0\}"),
    (lambda n, f: [n.relu(f(0, "EQ")) * 0.5, n.relu(f(0, "B")), n.relu(f(0, "B"))], r"not one-hot: \{'OA': 0.5\}"),
    (lambda n, f: [n.relu(f(0, "EQ") + f(0, "A")), n.relu(f(0, "B")), n.relu(f(0, "B"))], "still writing after 64 tokens"),
])
def test_simulator_reports_outputs_that_are_not_one_hot_and_machines_that_never_stop(tok, outputs, message):
    _out, error = simulator(tok, stack2_machine(outputs)).run(ids_of(tok, "a x"))
    assert error is not None
    assert re.search(message, error)


def test_simulator_flags_are_the_symbols_listing_each_token(tok):
    spec = {**COPY_SPEC, "text": {**COPY_SPEC["text"], "A": ["a", "c"]}}
    sim = simulator(tok, spec)
    flags = sim.flags(ids_of(tok, "a c x b z"))
    assert flags.tolist() == [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]]
    assert sim.flags([]).shape == (0, 3)
    out, error = sim.run(ids_of(tok, "c x"))
    assert (tok.decode(out), error) == ("a z", None)

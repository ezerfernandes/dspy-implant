"""The machine registry: names, families, "all", descriptions and trigger text. No model needed."""

import pytest
from micromachines import BBH_MACHINES, DESCRIPTION, SPECS

from dspy_implant import registry
from dspy_implant.registry import FAMILIES, default_machines, describe, family_of, needs_veto, resolve_machines, trigger_text

DEFAULTS = ("calc_s4", "sum_fn", "expr_n", "liesnat", "boolnat", "navnat", "time_n", "track_nat", "logic_nat")


def test_all_means_the_default_of_every_family():
    assert resolve_machines("all") == default_machines() == DEFAULTS
    assert set(DEFAULTS) == set(BBH_MACHINES)  # upstream's BBH set, attached with the calculator's zero_os=False


def test_families_cover_every_spec_exactly_once():
    members = [m for ms in FAMILIES.values() for m in ms]
    assert sorted(members) == sorted(SPECS)
    assert len(members) == len(set(members))


def test_lists_are_validated_and_keep_their_order():
    assert resolve_machines(["expr_n", "calc_s4"]) == ("expr_n", "calc_s4")
    assert resolve_machines(["calc_s3"]) == ("calc_s3",)
    assert resolve_machines([]) == ()


@pytest.mark.parametrize(("names", "match"), [
    (["calc_s9"], "unknown machine 'calc_s9'"),
    (["calc_s3", "calc_s4"], "'calc_s3' and 'calc_s4' are both in the 'calc' family"),
    (["sum", "liesnat", "sum_fn"], "'sum' and 'sum_fn' are both in the 'sum' family"),
    (["expr_n", "expr_n"], "'expr_n' is listed twice"),
    (["calc"], "cannot be attached"),
    (["calc_s"], "'CSN'"),
    (["calc_s2"], "'CSN'"),
    ("some", "list of machine names or 'all'"),
])
def test_bad_machine_lists_raise_clear_errors(names, match):
    with pytest.raises(ValueError, match=match):
        resolve_machines(names)


def test_family_conflict_error_explains_why():
    with pytest.raises(ValueError, match="writes add, so attach at most one per family"):
        resolve_machines(["calc_s3", "calc_s4"])


def test_a_machine_outside_the_families_is_its_own_family(monkeypatch):
    monkeypatch.setitem(SPECS, "writer_made", {"out": ["Z"]})
    assert family_of("writer_made") == "writer_made"
    assert resolve_machines(["calc_s4", "writer_made"]) == ("calc_s4", "writer_made")
    assert describe("writer_made") == "machine writer_made"
    assert trigger_text("writer_made") is None


def test_descriptions():
    for name in DEFAULTS:
        assert describe(name) == DESCRIPTION[name]
    assert describe("sum") == f"variant of sum_fn: {DESCRIPTION['sum_fn']}"
    assert describe("expr").startswith("variant of expr_n")


def test_veto_machines():
    assert needs_veto("calc_s4")
    assert not needs_veto("calc_s3")
    assert not needs_veto("sum_fn")


def _alts(text):
    return list(text) if isinstance(text, (list, tuple)) else [text]


@pytest.mark.parametrize("name", DEFAULTS)
def test_every_default_machine_has_a_trigger_text(name):
    text = trigger_text(name)
    assert text
    assert len(text) > 40
    t = registry.TRIGGERS[name]
    if t.example is None:
        assert name == "logic_nat"  # needs a question in its closed 50-object vocabulary; checked by hand only
        return
    # the example contains the text of the machine's key symbol (where its state is read)
    spec = SPECS[name]
    assert any(a in t.example for a in _alts(spec["text"][spec["key"]])), (name, spec["key"])


def test_calculator_trigger_text():
    text = trigger_text("calc_s4")
    assert "`a * b =`" in text
    assert "after `=`" in text
    assert "start of an output field" in text
    assert trigger_text("calc_s3") == text

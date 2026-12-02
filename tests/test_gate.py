"""The call gate (bead p1v.3): the probe's decisions and latch, its fit, its hook in ImplantSet and ImplantBackend, the
false-fire definition, fire-state collection and the number questions, on synthetic tensors and the tiny model."""

import copy
import math

import dspy
import pytest
import torch
from dspy_wsp.backends.base import LOADED_BACKENDS
from micromachines import SPECS, make_out_dirs

from dspy_implant import ImplantBackend, load_compiled
from dspy_implant.arithmetic import metric
from dspy_implant.backend import ImplantEngine
from dspy_implant.gate import CallGate, GatedProgram, collect_fire_states, count_fires, fire_summary, fires, fit_gate, fit_probe, gate_rates, is_true_fire
from dspy_implant.gate.fires import FireState
from dspy_implant.gate.probe import auroc
from dspy_implant.gate.questions import FAMILIES, KIND, make_number_questions
from dspy_implant.optimizer import ImplantProgram
from dspy_implant.rl.program import ProgramReplay

from test_backend import KW, StubMachine
from tiny import make_tiny_model

D = 4
IDENTITY = torch.nn.Identity()


def probe_on_first_coordinate():
    """A gate for machine 'm' that blocks iff the state's first coordinate is negative."""
    return CallGate({"m": (torch.tensor([1.0, 0.0, 0.0, 0.0]), 0.0)})


def writes_at(rows, steps, cells):
    """(rows, steps, D) writes, nonzero exactly at the (row, step) pairs in `cells`."""
    w = torch.zeros(rows, steps, D)
    for r, t in cells:
        w[r, t] = 1.0
    return w


# --- the gate's decisions on synthetic passes ---------------------------------------------------
def test_a_span_is_decided_at_its_first_write_and_a_blocked_span_stays_blocked_until_the_machine_falls_silent():
    gate = probe_on_first_coordinate()
    h = torch.ones(2, 7, D)
    h[0, 1, 0] = -1.0  # row 0's first span starts at 1: blocked
    h[0, 2, 0] = -5.0  # mid-span: never read
    h[1, 3, 0] = -1.0  # mid-span on row 1 (its span starts at 2): never read
    w = writes_at(2, 7, [(0, 1), (0, 2), (0, 3), (0, 5), (1, 2), (1, 3)])
    with gate.recording() as log:
        out = gate(h, {"m": w}, norm=IDENTITY, prime=True, first_offset=-6)["m"]
    assert out[0, 1:4].abs().sum() == 0  # the whole first span of row 0
    assert torch.equal(out[0, 5], w[0, 5])  # a new span: a new decision (h[0, 5, 0] = 1 passes)
    assert torch.equal(out[1], w[1])
    assert [(d.row, d.offset, d.blocked) for d in log] == [(0, -5, True), (1, -4, False), (0, -1, False)]
    assert [d.score for d in log] == [-1.0, 1.0, 1.0]
    assert all(d.state is None for d in log)


def test_the_latch_carries_over_decode_steps_and_a_prompt_pass_starts_over():
    gate = probe_on_first_coordinate()
    neg, pos = -torch.ones(1, 1, D), torch.ones(1, 1, D)
    one = torch.ones(1, 1, D)
    prompt_h = torch.ones(1, 3, D)
    prompt_h[0, 2, 0] = -1.0
    with gate.recording() as log:
        out = gate(prompt_h, {"m": writes_at(1, 3, [(0, 2)])}, norm=IDENTITY, prime=True, first_offset=-2)["m"]
        assert out.abs().sum() == 0  # blocked at the prompt's last position (offset 0)
        assert gate(pos, {"m": one}, norm=IDENTITY, prime=False, first_offset=1)["m"].abs().sum() == 0  # same span: still blocked
        assert gate(pos, {"m": torch.zeros(1, 1, D)}, norm=IDENTITY, prime=False, first_offset=2)["m"].abs().sum() == 0  # silent: span ends
        assert torch.equal(gate(pos, {"m": one}, norm=IDENTITY, prime=False, first_offset=3)["m"], one)  # a new span, passed
        assert torch.equal(gate(neg, {"m": one}, norm=IDENTITY, prime=False, first_offset=4)["m"], one)  # mid-span: not re-decided
        out = gate(neg, {"m": one}, norm=IDENTITY, prime=True, first_offset=0)["m"]  # a new prompt: a new span, blocked
    assert out.abs().sum() == 0
    assert [(d.offset, d.blocked) for d in log] == [(0, True), (3, False), (0, True)]


def test_a_teacher_forced_read_takes_the_same_decisions_as_decoding_token_by_token():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(3, 12, D, generator=g)
    nz = torch.rand(3, 12, generator=g) < 0.5
    w = torch.randn(3, 12, D, generator=g) * nz[..., None]
    probe = {"m": (torch.randn(D, generator=g), 0.1)}
    whole = CallGate(probe)
    with whole.recording() as log_whole:
        at_once = whole(h, {"m": w}, norm=IDENTITY, prime=True, first_offset=-4)["m"]
    stepwise = CallGate(probe)
    with stepwise.recording() as log_steps:
        parts = [stepwise(h[:, :5], {"m": w[:, :5]}, norm=IDENTITY, prime=True, first_offset=-4)["m"]]
        parts += [stepwise(h[:, t : t + 1], {"m": w[:, t : t + 1]}, norm=IDENTITY, prime=False, first_offset=t - 4)["m"] for t in range(5, 12)]
    assert torch.equal(at_once, torch.cat(parts, 1))
    assert [(d.row, d.offset, d.blocked) for d in log_whole] == sorted(((d.row, d.offset, d.blocked) for d in log_steps), key=lambda x: (x[1], x[0]))
    assert any(d.blocked for d in log_whole)
    assert any(not d.blocked for d in log_whole)
    assert whole.counts == stepwise.counts == {"m": {"decided": len(log_whole), "blocked": sum(d.blocked for d in log_whole)}}


def test_machines_without_a_probe_pass_and_record_their_states_when_asked():
    gate = CallGate()
    h = torch.randn(2, 3, D)
    w = writes_at(2, 3, [(0, 0), (1, 2)])
    with gate.recording(states=True) as log:
        out = gate(h, {"other": w}, norm=IDENTITY, prime=True, first_offset=-2)
    assert out["other"] is w
    assert [(d.row, d.offset, d.score, d.blocked) for d in log] == [(0, -2, None, False), (1, 0, None, False)]
    assert torch.equal(log[0].state, h[0, 0])
    assert torch.equal(log[1].state, h[1, 2])


def test_the_score_reads_the_post_norm_state():
    norm = torch.nn.LayerNorm(D, elementwise_affine=False)
    gate = CallGate({"m": (torch.tensor([1.0, 0.0, 0.0, 0.0]), 0.0)})
    h = torch.tensor([[[10.0, 20.0, 30.0, 40.0]]])  # positive, but below its row mean after the norm
    with gate.recording(states=True) as log:
        out = gate(h, {"m": torch.ones(1, 1, D)}, norm=norm, prime=True, first_offset=0)["m"]
    assert out.abs().sum() == 0
    assert torch.allclose(log[0].state, norm(h[0, 0]))


def test_save_and_load_keep_the_probes_and_name_the_file(tmp_path):
    gate = CallGate({"m": (torch.arange(4.0), -0.5)}, host_key="host@main:abc", info={"fit": {"m": {"theta": 1.5}}})
    assert gate.path is None
    path = gate.save(tmp_path / "g" / "gate.pt")
    assert gate.path == path
    back = CallGate.load(path)
    assert back.path == path.resolve()
    assert torch.equal(back.probes["m"][0], torch.arange(4.0))
    assert back.probes["m"][1] == -0.5
    assert back.info == {"fit": {"m": {"theta": 1.5}}}
    assert back.host_key == "host@main:abc"
    torch.save({"format": 99}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not a call gate file"):
        CallGate.load(tmp_path / "other.pt")


# --- fitting ---------------------------------------------------------------------------------------
def test_auroc_counts_ties_as_half():
    assert auroc(torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([0, 0, 1, 1])) == 0.75
    assert auroc(torch.tensor([1.0, 1.0]), torch.tensor([0, 1])) == 0.5
    assert math.isnan(auroc(torch.tensor([1.0, 2.0]), torch.tensor([1, 1])))


def separable(n=40, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2 * n, d, generator=g)
    x[:n, 0] += 4.0
    x[n:, 0] -= 4.0
    return x, torch.tensor([1.0] * n + [0.0] * n)


def test_fit_probe_separates_true_from_false_fires_and_folds_the_threshold_into_the_bias():
    from dspy_implant.gate.probe import split_groups

    x, y = separable()
    w, b, report = fit_probe(x, y, holdout=0.25, pass_true=1.0, seed=0)
    passes = x @ w + b >= 0  # the folded probe: veto iff w.h + b < 0
    train = split_groups(list(range(len(x))), 0.25, seed=0)
    assert passes[train & (y == 1)].all()  # pass_true=1.0 keeps every training true fire
    assert report["train"]["true_passed"] == 1.0
    for split, mask in (("train", train), ("test", ~train)):
        assert report[split]["true_passed"] == passes[mask & (y == 1)].float().mean().item()
        assert report[split]["false_blocked"] == (~passes[mask & (y == 0)]).float().mean().item()
    assert report["test"]["auroc"] == 1.0
    assert report["test"]["false_blocked"] == 1.0
    assert report["states"] == 80
    assert report["dim"] == 8
    assert report["test"]["true"] + report["test"]["false"] == 20


def test_fit_probe_threshold_passes_the_share_of_true_fires_it_is_asked_to():
    x, y = separable(n=200, seed=1)
    x[:200, 0] -= 3.5  # overlapping classes
    _, _, report = fit_probe(x, y, holdout=0.0, pass_true=0.9)
    assert report["test"] is None
    assert report["train"]["true_passed"] == pytest.approx(0.9, abs=0.006)


def test_the_folded_probe_passes_every_training_true_fire_it_should_even_with_few_states_in_many_dimensions():
    # the CPU smoke's shape: a handful of 1024-d states. With the threshold exactly on the lowest true fire's score,
    # float32 rounding in the folded probe blocked that fire; the threshold now sits halfway to the next lower score.
    # Hidden-state-like: a few massive dimensions and some near-constant ones (the old fold failed 8 of these 20 seeds).
    from dspy_implant.gate.probe import split_groups

    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(13, 1024, generator=g)
        x[:, :4] = x[:, :4] * 5 + 300.0
        x[:, 4:64] = 2.0 + 1e-4 * torch.randn(13, 60, generator=g)
        x[:7, 64:72] += 1.5
        y = torch.tensor([1.0] * 7 + [0.0] * 6)
        w, b, report = fit_probe(x, y, holdout=0.2, pass_true=0.995, l2=0.01, seed=seed)
        train = split_groups(list(range(13)), 0.2, seed=seed)
        assert report["train"]["true_passed"] == 1.0
        assert (x[train & (y == 1)] @ w + b >= 0).all()  # in float32, as the gate scores
        assert (x[train & (y == 0)] @ w + b < 0).all()


def test_fit_probe_needs_both_kinds_of_fire():
    x, _ = separable()
    with pytest.raises(ValueError, match="true and false fires"):
        fit_probe(x, torch.ones(len(x)))


def test_the_split_keeps_an_items_fires_together():
    from dspy_implant.gate.probe import split_groups

    groups = [i // 3 for i in range(60)]  # three fires per item
    train = split_groups(groups, 0.3, seed=0)
    for g in set(groups):
        assert len({bool(train[i]) for i in range(60) if groups[i] == g}) == 1
    assert 0 < int((~train).sum()) < 60


def test_fit_gate_fits_each_machine_with_both_kinds_and_skips_the_others():
    x, y = separable(n=20)
    states = [FireState(i, "calc", 0, "1", bool(y[i]), x[i]) for i in range(len(x))]
    states += [FireState(i, "sum", 0, "1", true=True, state=x[i]) for i in range(5)]
    gate = fit_gate(states, host_key="h", holdout=0.2, pass_true=1.0)
    assert gate.host_key == "h"
    assert set(gate.probes) == {"calc"}
    assert gate.info["fit"]["sum"]["probe"] is None
    assert "true and false" in gate.info["fit"]["sum"]["why"]
    assert gate.info["fit"]["calc"]["train"]["true_passed"] == 1.0
    assert gate.info["settings"] == {"holdout": 0.2, "pass_true": 1.0}


def test_gate_rates_score_the_gates_decision_on_every_collected_fire():
    states = [FireState(0, "calc", 3, "1", true=True, state=torch.tensor([1.0, 0, 0, 0])),
              FireState(1, "calc", 3, "2", true=True, state=torch.tensor([-1.0, 0, 0, 0])),
              FireState(2, "calc", 3, "3", true=False, state=torch.tensor([-2.0, 0, 0, 0])),
              FireState(3, "calc", 3, "4", true=False, state=torch.tensor([2.0, 0, 0, 0])),
              FireState(4, "other", 3, "5", true=False, state=torch.tensor([-2.0, 0, 0, 0]))]
    gate = CallGate({"calc": (torch.tensor([1.0, 0.0, 0.0, 0.0]), 0.0)})
    assert gate_rates(gate, states) == {"true": 2, "false": 3, "true_passed": 1, "false_blocked": 1, "true_pass_rate": 0.5, "false_block_rate": 1 / 3}
    assert math.isnan(gate_rates(gate, states[2:])["true_pass_rate"])


# --- fires and the false-fire definition ---------------------------------------------------------------
def w(offset, symbol, token, machine="calc_s4"):
    return {"offset": offset, "machine": machine, "symbol": symbol, "token_id": 0, "token": token}


SUM = [w(12, "OS", " "), w(13, "9", "9"), w(14, "1", "1"), w(15, "8", "8"), w(16, "4", "4"), w(17, "7", "7"), w(18, "OE", ".")]


def test_fires_group_consecutive_writes_per_machine_and_drop_control_symbols_from_the_value():
    found = fires([*SUM, w(30, "-", " -"), w(31, "3", "3"), w(32, "OE", "\n"), w(31, "Z", "z", machine="stub")])
    assert [(f.machine, f.offset, f.value) for f in found] == [("calc_s4", 12, "91847"), ("calc_s4", 30, "-3"), ("stub", 31, "z")]
    assert found[0].symbols == ("OS", "9", "1", "8", "4", "7", "OE")


def test_a_fire_is_true_when_it_writes_the_gold_answer():
    (f,) = fires(SUM)
    assert is_true_fire(f, "91847")
    assert is_true_fire(f, "91,847")  # numbers compare as numbers
    assert not is_true_fire(f, "85419")  # 'Which is larger, 85419 or 6428?': the sum is a false fire
    (neg,) = fires([w(0, "-", " -"), w(1, "3", "3")])
    assert is_true_fire(neg, "−3")  # the Unicode minus the arithmetic generator uses
    (word,) = fires([w(4, "W_Y", " Yes", machine="liesnat")])
    assert is_true_fire(word, "yes")
    assert not is_true_fire(word, "No")


def test_count_fires_and_fire_summary_over_harness_rows():
    calls = [{"writes": SUM}, {"writes": [w(3, "5", "5")]}]
    assert count_fires(calls, "5") == {"fires": 2, "true": 1, "false": 1}
    rows = [{"id": "val_0", "calls": calls}, {"id": "val_1", "calls": [{"writes": []}]}, {"id": "val_2", "calls": [{"writes": SUM}]},
            {"id": "other", "calls": [{"writes": SUM}]}]
    s = fire_summary(rows, {"val_0": "5", "val_1": "7", "val_2": "91847"})
    assert s == {"items": 3, "fires": 3, "true": 2, "false": 1, "items_fired": 2, "items_with_false_fire": 1, "false_per_item": 1 / 3,
                 "share_with_false_fire": 1 / 3}


# --- number questions -------------------------------------------------------------------------------
def test_number_questions_are_seeded_distinct_and_answered_by_one_of_their_numbers():
    qs = make_number_questions(60, seed=3)
    assert [q.question for q in qs] == [q.question for q in make_number_questions(60, seed=3)]
    assert len({q.question for q in qs}) == 60
    assert {q.family for q in qs} == set(FAMILIES)
    for q in qs:
        assert q.kind == KIND
        assert set(q.inputs().keys()) == {"question"}
        a, b, ans = q.a, q.b, int(q.answer)
        assert str(a) in q.question
        assert str(b) in q.question
        want = {"larger": max(a, b), "smaller": min(a, b), "more_digits": a if len(str(a)) > len(str(b)) else b}[q.family]
        assert ans == want
        assert a != b
        assert (q.family != "more_digits" or len(str(a)) != len(str(b)))
        assert metric(q, dspy.Prediction(answer=q.answer)).score == 1.0


def test_number_questions_skip_excluded_texts_and_need_two_digit_counts_for_more_digits():
    first = make_number_questions(10, seed=5)
    again = make_number_questions(10, seed=5, exclude=[q.question for q in first])
    assert not {q.question for q in first} & {q.question for q in again}
    with pytest.raises(ValueError, match="two digit counts"):
        make_number_questions(3, seed=0, digits=(4, 4), families=["more_digits"])


# --- the hook on the tiny model -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture
def backend(tiny_dir):
    return ImplantBackend(str(tiny_dir), **KW)


@pytest.fixture(scope="module")
def zp_dirs(tiny_dir):
    """The tiny host's write directions for 'z' and 'p', solved once (every backend loads the same weights)."""
    b = ImplantBackend(str(tiny_dir), **KW)
    z, p = (b.tokenizer.convert_tokens_to_ids(t) for t in "zp")
    with torch.enable_grad():
        return make_out_dirs(b.model, [z, p])


class SpanStub(StubMachine):
    """Writes 'z' after 'x', then 'p' after 'z': a two-token span."""

    def __init__(self, x_emb, z_emb, z_dir, p_dir, gain=1e4):
        super().__init__(x_emb, z_dir, gain)
        self.name = "span"
        self.register_buffer("trigger", torch.stack([x_emb, z_emb]).float())
        self.register_buffer("out_dirs", torch.stack([z_dir, p_dir]).float())

    def symbols(self, emb):
        return (emb.float()[..., None, :] == self.trigger).all(-1).float()


class CountingStub(torch.nn.Module):
    """Writes 'z' then 'p' at completion offsets 2 and 3 of every row, whatever it reads (the tiny host only says <unk>)."""

    def __init__(self, z_dir, p_dir, gain=1e4):
        super().__init__()
        self.name, self.gain, self.n = "count", gain, 0
        self.register_buffer("out_dirs", torch.stack([z_dir, p_dir]).float())

    def symbols(self, emb):
        return torch.zeros(*emb.shape[:-1], 2)

    def prime_sym(self, sym):
        self.n, self.state = 0, (sym[:, -1:].clone(),)
        return sym

    def step(self, emb):
        self.n += 1
        e = torch.zeros(emb.shape[0], 1, 2)
        if self.n in (2, 3):
            e[:, 0, self.n - 2] = 1.0
        return (e @ self.out_dirs) * self.gain, e[:, 0]


@pytest.fixture
def span(backend, monkeypatch, zp_dirs):
    monkeypatch.setitem(SPECS, "span", {"out": ["Z", "P"]})
    monkeypatch.setitem(SPECS, "count", {"out": ["Z", "P"]})
    emb = backend.model.get_input_embeddings().weight.detach()
    x, z = (backend.tokenizer.convert_tokens_to_ids(t) for t in "xz")
    backend._machines["span"] = SpanStub(emb[x], emb[z], zp_dirs[0], zp_dirs[1])
    backend._machines["count"] = CountingStub(zp_dirs[0], zp_dirs[1])
    backend.set_implants(["span"])
    return backend


BLOCK_ALL = {"span": (torch.zeros(64), -1.0)}
PASS_ALL = {"span": (torch.zeros(64), 1.0)}
PROMPTS = ["a b x", "c x d", "e f g"]


def outputs(calls):
    return [(c.completion, c.writes) for c in calls]


def test_the_span_stub_writes_two_tokens_after_its_trigger(span):
    call = span.generate("a b x")
    assert call.completion.split()[:2] == ["z", "p"]
    assert [(f.offset, f.symbols) for f in fires(call.writes)] == [(0, ("Z", "P"))]


def test_a_gate_that_passes_changes_nothing(span):
    batched, single = outputs(span.generate_batch(PROMPTS)), outputs([span.generate(p) for p in PROMPTS])
    assert any(writes for _, writes in batched)
    for gate in (CallGate(), CallGate(PASS_ALL)):
        span.set_gate(gate)
        assert outputs(span.generate_batch(PROMPTS)) == batched
        assert outputs([span.generate(p) for p in PROMPTS]) == single


def test_a_blocking_gate_leaves_the_plain_hosts_tokens(span, tiny_dir):
    plain = ImplantBackend(str(tiny_dir), **KW)
    span.set_gate(CallGate(BLOCK_ALL))
    got = span.generate_batch(PROMPTS)
    assert [c.writes for c in got] == [(), (), ()]
    assert [c.completion for c in got] == [c.completion for c in plain.generate_batch(PROMPTS)]
    # a teacher-forced read goes through the same hook: the logits are the plain host's
    ids = span.tokenizer("a b x z p x", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        assert torch.equal(span.model(input_ids=ids).logits, plain.model(input_ids=ids).logits)
        span.set_gate(None)
        assert not torch.equal(span.model(input_ids=ids).logits, plain.model(input_ids=ids).logits)


def test_the_backend_keeps_its_gate_across_implant_changes(span):
    gate = CallGate(PASS_ALL)
    span.set_gate(gate)
    span.set_implants(["count"])
    assert span._implants.gate is gate
    span.set_implants([])
    span.set_implants(["span"])
    assert span._implants.gate is gate
    assert span.gate is gate
    span.set_gate(None)
    assert span._implants.gate is None


def test_the_backend_records_the_gates_file_and_refuses_to_save_a_gate_without_one(span, tmp_path, tiny_dir):
    span.set_gate(CallGate(PASS_ALL))
    assert span.init_kwargs()["gate"] is None
    with pytest.raises(ValueError, match="call gate has no file"):
        ImplantEngine(span).dump_state()
    gate = CallGate(BLOCK_ALL)
    path = gate.save(tmp_path / "gate.pt")
    span.set_gate(gate)
    assert span.init_kwargs()["gate"] == str(path)
    ImplantEngine(span).dump_state()
    by_path = ImplantBackend(str(tiny_dir), gate=path, **KW)
    assert isinstance(by_path.gate, CallGate)
    assert by_path.gate.path == path
    assert by_path.init_kwargs()["gate"] == str(path)


@pytest.fixture
def stub_built(monkeypatch, zp_dirs):
    """Build 'stub' (writes z after x) wherever a backend builds machines, so a reloaded backend has it too."""
    monkeypatch.setitem(SPECS, "stub", {"out": ["Z"]})

    def build(model, tok, name, **kw):
        return StubMachine(model.get_input_embeddings().weight[tok.convert_tokens_to_ids("x")].detach(), zp_dirs[0])

    monkeypatch.setattr("dspy_implant.backend.build_machine", build)
    LOADED_BACKENDS.clear()
    yield
    LOADED_BACKENDS.clear()


def test_a_saved_program_reloads_with_its_gate(tiny_dir, tmp_path, stub_built):
    from dspy_wsp.forward import copy_program

    backend = ImplantBackend(str(tiny_dir), implants=["stub"], **KW)
    path = CallGate({"stub": (torch.zeros(64), -1.0)}).save(tmp_path / "gate.pt")
    backend.set_gate(path)
    compiled = ImplantProgram(copy_program(dspy.Predict("question -> answer"), backend.lm()), backend, implants=["stub"])
    compiled.save(tmp_path / "prog.json")
    LOADED_BACKENDS.clear()
    back = load_compiled(tmp_path / "prog.json", dspy.Predict("question -> answer"))
    assert back._backend is not backend
    assert back._backend.gate.path == path.resolve()
    assert set(back._backend.gate.probes) == {"stub"}


class SeesGate(dspy.Module):
    """A program that notes the backend's gate when it runs."""

    def __init__(self, backend):
        super().__init__()
        self.read_gate, self.seen = lambda: backend.gate, []  # a function: deep copies share it

    def forward(self, question):
        self.seen.append(self.read_gate())
        return dspy.Prediction(answer=question)


def test_a_gate_bound_to_another_host_is_refused(span):
    with pytest.raises(ValueError, match="fit on host 'other-host'"):
        span.set_gate(CallGate(PASS_ALL, host_key="other-host"))
    assert span.gate is None
    span.set_gate(CallGate(PASS_ALL, host_key=span.host_key))
    assert span.gate.host_key == span.host_key


def test_the_gate_counts_the_spans_it_decides_and_blocks(span):
    gate = CallGate(BLOCK_ALL)
    span.set_gate(gate)
    span.generate_batch(["a b x", "c x d x", "e f g"])
    assert gate.counts == {"span": {"decided": 3, "blocked": 3}}  # one span after each x (blocked, so no 'z' to continue it)


def test_gated_program_sets_its_gate_and_copies_share_it(span):
    gate = CallGate(PASS_ALL)
    prog = GatedProgram(SeesGate(span), span, gate=gate, implants=["span"])
    dup = copy.deepcopy(prog)
    assert dup.gate is gate
    assert dup._backend is span
    dup(question="a b x")
    assert dup.program.seen[-1] is gate
    assert span.gate is gate
    GatedProgram(dup.program, span, gate=None, implants=["span"])(question="a b x")
    assert dup.program.seen[-1] is None
    assert span.gate is None


# --- collecting fire-start states on the tiny model -------------------------------------------------------
def test_collect_fire_states_labels_every_completion_fire_and_restores_the_gate(span):
    program = dspy.ChainOfThought("question -> answer")
    examples = [dspy.Example(question=q, answer=ans).with_inputs("question") for q, ans in (("a", "zp"), ("b", "no"), ("c", "zp"), ("d", "x"))]
    before = CallGate(PASS_ALL)
    span.set_gate(before)
    states, calls = collect_fire_states(span, program, examples, implants=["count"], batch_size=3, max_tokens=8)
    assert span.gate is before
    assert span.implants == ("span",)  # the attached set is restored
    want = [(i, f.offset, f.value) for i, c in enumerate(calls) for f in fires(c.writes)]
    assert want, "the span stub should fire in the completions"
    assert want == [(i, 2, "zp") for i in range(4)]
    assert [(s.item, s.offset, s.value) for s in states] == want
    assert [s.true for s in states] == [True, False, True, False]
    assert all(s.state.shape == (64,) and s.machine == "count" for s in states)
    # the state is the host's post-norm hidden state where the fire starts: the position fed the completion's 2nd token
    replay = ProgramReplay(program, span, metric, dspy.ChatAdapter())
    prompt = replay.prompt(examples[0])
    ids = span.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    (call,), = span.sample([prompt], n=1, temperature=0.0, max_tokens=8)
    full = torch.cat([ids, torch.tensor([list(call.token_ids[:2])])], 1)
    span.set_implants([])
    with torch.no_grad():
        h = span.model.model(input_ids=full).last_hidden_state[0, -1]
    assert torch.allclose(states[0].state, h, atol=1e-5)

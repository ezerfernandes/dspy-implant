"""The machine verifier (dspy_implant.verifier) on the tiny host: size, exactness, reader, head and silence."""

import json

import micromachines
import pytest
import torch
from micromachines.hdl import Net, compile_net
from toy_machines import COPY_SPEC, copy_ref

from dspy_implant import _writer_kernel as wk
from dspy_implant import implants as implants_mod
from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf

from tiny import make_tiny_model

# the copy machine on the tiny vocabulary: three contexts where it writes, three where it stays silent
CASES = ["a x", "b x", "c a x", "c x", "x", "b"]
FEW = vf.Limits(min_firing_cases=3, min_silent_cases=3)


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny") / "model")


@pytest.fixture(scope="module")
def host(tiny_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval(), AutoTokenizer.from_pretrained(tiny_dir)


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


@pytest.fixture
def machines(host, tmp_path):
    """Register machines the way the writer's kernel does; returns the machines folder."""
    return tmp_path / "work" / "machines"


def register(host, machines, name="copy", spec=COPY_SPEC, reference=copy_ref, cases=CASES):
    wk.MachineAPI(host[1], machines.parent).register_machine(name, spec, reference, cases)
    del mf.SPECS[name]  # the host starts from the folder, not from the kernel's objects


def verify(host, machines, name="copy", **kw):
    model, tok = host
    return vf.verify_machine(machines, name, model=model, tok=tok, host_key="tiny", **{"limits": FEW, **kw})


def fires_on_a():
    """A machine that writes 'z' after every 'a': it fires on ordinary prose ('a' is the article)."""

    def build():
        n1 = Net(2)
        n2 = Net(3)
        return compile_net(n1, [n1.relu(n1.inp(1))]), compile_net(n2, [n2.relu(n2.inp(0))])

    spec = {"build": build, "syms": ["A", "EQ"], "out": ["END"], "key": "EQ", "K": 1, "W": 1, "text": {"A": "a", "EQ": "x", "END": "z"}}
    return spec, lambda context: "z" if context.split()[-1:] == ["a"] else ""


# --- a correct machine -----------------------------------------------------------------------------------------------
def test_a_correct_toy_machine_passes_every_gate(host, machines):
    register(host, machines)
    verdict = verify(host, machines)
    assert verdict.passed, verdict.summary()
    assert [g.name for g in verdict.gates] == list(vf.GATES)
    assert verdict.fingerprint == mf.read_machine(machines, "copy").fingerprint
    assert verdict.machine.fingerprint == verdict.fingerprint
    assert verdict.machine.data == mf.read_machine(machines, "copy").data
    assert "machine" not in verdict.to_dict()
    assert mf.SPECS["copy"]["key"] == verdict.machine.data["key"]
    assert verdict.gate("exactness").detail == "6 cases (3 where it writes, 3 where it stays silent); all match the reference"
    assert verdict.gate("size").detail == "5 ReLU units, 16 nonzero weights, largest |weight| 2"
    assert verdict.gate("head").detail.startswith("every write wins the host's argmax; worst margin ")
    assert verdict.gate("silence").detail.startswith(f"no write on {len(vf.QUESTIONS) * len(vf.ANSWERS)} neutral texts and 9 with one of "
                                                    "its symbol tokens spliced in (")
    assert verdict.gate("silence").detail.endswith("read as one of its symbols); logits bit-identical on 16 of them")
    lines = verdict.summary().splitlines()
    assert lines[0] == f"verify copy: PASSED (fingerprint {verdict.fingerprint[:12]})"
    assert [line.split(":")[0].strip() for line in lines[1:]] == list(vf.GATES)
    assert json.loads(json.dumps(verdict.to_dict()))["passed"] is True


# --- exactness -------------------------------------------------------------------------------------------------------
def test_a_wrong_reference_fails_exactness(host, machines):
    register(host, machines, reference=lambda context: "b z" if context.endswith("a x") else copy_ref(context))
    verdict = verify(host, machines)
    assert not verdict.passed
    gate = verdict.gate("exactness")
    assert not gate.passed
    assert gate.detail.endswith("; 2 wrong")
    assert gate.examples == ["'a x' -> 'a z' (reference: 'b z')", "'c a x' -> 'a z' (reference: 'b z')"]
    assert all(verdict.gate(g).passed for g in ("size", "reader", "head", "silence"))
    assert "    'a x' -> 'a z' (reference: 'b z')" in verdict.summary()


def test_exactness_needs_enough_cases_where_the_machine_writes_and_stays_silent(host, machines):
    register(host, machines)
    gate = verify(host, machines, limits=vf.Limits()).gate("exactness")
    assert not gate.passed
    assert gate.detail == ("6 cases (3 where it writes, 3 where it stays silent); at least 20 where it writes and 10 where it stays silent "
                           "are needed: pass them as register_machine(..., cases=[...])")


def test_exactness_reports_outputs_that_are_not_one_hot(host, machines):
    def build():
        c1, c2 = COPY_SPEC["build"]()
        w = c2["out"][1].copy()
        w[1] = w[0]  # OB fires together with OA
        return c1, {**c2, "out": (c2["out"][0], w, c2["out"][2])}

    register(host, machines, spec={**COPY_SPEC, "build": build})
    gate = verify(host, machines).gate("exactness")
    assert not gate.passed
    assert gate.examples[0] == "'a x': after 0 written tokens the output is not one-hot: {'OA': 1.0, 'OB': 1.0}"


def test_exactness_fails_when_the_host_tokenizer_splits_a_symbol(host, machines, monkeypatch):
    register(host, machines)

    def split(tok, data):
        msg = "text['A']: 'a' is 2 tokens of the host"
        raise mf.MachineError(msg)

    monkeypatch.setattr(mf, "token_ids", split)
    verdict = verify(host, machines)
    assert verdict.gate("exactness").detail == "text['A']: 'a' is 2 tokens of the host"
    assert verdict.gate("reader").detail == "text['A']: 'a' is 2 tokens of the host"
    assert verdict.gate("head") is None
    assert not verdict.passed


# --- silence ---------------------------------------------------------------------------------------------------------
def test_a_machine_that_fires_on_neutral_text_fails_silence(host, machines):
    spec, reference = fires_on_a()
    register(host, machines, name="loud", spec=spec, reference=reference, cases=["a", "b a", "c a", "b", "x", "a b"])
    verdict = verify(host, machines, name="loud")
    assert verdict.gate("exactness").passed
    gate = verdict.gate("silence")
    assert not gate.passed
    assert gate.detail.startswith("it writes ")
    assert gate.detail.endswith(f"times on {len(vf.QUESTIONS) * len(vf.ANSWERS)} neutral texts and 6 with one of its symbol tokens spliced in")
    assert len(gate.examples) == vf.SHOWN
    assert gate.examples[0].endswith(": writes END")
    assert not verdict.passed


def test_silence_compares_the_full_logits_with_the_plain_host(host, machines, monkeypatch):
    register(host, machines)

    class Noisy:  # an attachment that writes nothing the verifier can see but still moves the logits
        def __init__(self, model, nets):
            self.hook = model.lm_head.register_forward_hook(lambda module, args, out: out + 1)

        def detach(self):
            self.hook.remove()

    monkeypatch.setattr(implants_mod, "ImplantSet", Noisy)
    gate = verify(host, machines, limits=vf.Limits(min_firing_cases=3, min_silent_cases=3, logit_texts=2)).gate("silence")
    assert not gate.passed
    assert gate.detail == "its write is zero, but the host's logits change"
    assert gate.examples == ["text 0 with 'a' spliced in at token 13: the logits differ from the plain host's",
                             "text 0: the logits differ from the plain host's"]


def test_silence_uses_the_given_texts(host, machines):
    register(host, machines)
    gate = verify(host, machines, texts=["the end", "a b c", "c x"]).gate("silence")
    assert gate.passed
    assert gate.detail == ("no write on 3 neutral texts and 9 with one of its symbol tokens spliced in (37 tokens, 21 of them read as one of "
                           "its symbols); logits bit-identical on 11 of them")
    gate = verify(host, machines, texts=["the end", "b x"]).gate("silence")
    assert gate.examples[0] == "text 1, after 'b x': writes OB"


def test_silence_checks_every_position_not_only_the_last(host, machines):
    spec, reference = fires_on_a()
    register(host, machines, name="loud", spec=spec, reference=reference, cases=["a", "b a", "c a", "b", "x", "a b"])
    gate = verify(host, machines, name="loud", texts=["a b c d e"]).gate("silence")
    assert not gate.passed
    assert gate.examples[0] == "text 0, after 'a': writes END"  # the first of five tokens


def test_spliced_puts_each_symbol_alone_among_ordinary_tokens():
    corpus = [[1, 2, 3, 4], [9, 5, 9, 9], [7]]
    assert vf.spliced(corpus, [5, 9], per_symbol=2) == [
        (0, 2, [1, 2, 5, 3, 4]),  # 5 in the middle of text 0; text 1 is all symbols, so it has no lonely spot and is skipped
        (2, 0, [9, 7]),  # the only lonely spot in text 2 is its start
        (0, 2, [1, 2, 9, 3, 4]),
    ]


# --- reader and head -------------------------------------------------------------------------------------------------
def test_a_symbol_the_host_cannot_read_fails_the_reader_gate(host, machines, monkeypatch):
    register(host, machines)

    def not_separable(*args, **kwargs):
        msg = "symbol A is not linearly separable from the rest of the vocabulary"
        raise AssertionError(msg)

    monkeypatch.setattr(micromachines, "make_reader", not_separable)
    verdict = verify(host, machines)
    assert verdict.gate("reader").detail == "the host cannot read the symbols exactly: symbol A is not linearly separable from the rest of the vocabulary"
    assert verdict.gate("head") is None
    assert verdict.gate("silence") is None
    assert not verdict.passed


def test_a_write_that_loses_the_argmax_fails_the_head_gate(host, machines, monkeypatch):
    register(host, machines)

    def loses(model, net, out_ids, **kwargs):
        msg = "copy: the write for 'END' does not win the host's argmax (margin -0.5)"
        raise RuntimeError(msg)

    monkeypatch.setattr(implants_mod, "check_head", loses)
    verdict = verify(host, machines)
    assert verdict.gate("reader").passed
    assert verdict.gate("head").detail == "copy: the write for 'END' does not win the host's argmax (margin -0.5)"
    assert verdict.gate("silence") is None
    assert not verdict.passed


# --- size and files --------------------------------------------------------------------------------------------------
def test_a_machine_over_the_size_limits_fails_and_the_other_gates_do_not_run(host, machines):
    register(host, machines)
    verdict = verify(host, machines, limits=vf.Limits(max_units=4, max_nonzero_weights=10, max_abs_weight=1))
    size = verdict.gate("size")
    assert not size.passed
    assert size.detail == ("5 ReLU units, 16 nonzero weights, largest |weight| 2; too big or not exact: 5 ReLU units (limit 4); "
                           "16 nonzero weights (limit 10); a weight of magnitude 2 (limit 1)")
    assert [(g.name, g.passed, g.detail) for g in verdict.gates[1:]] == [(g, False, "not run: the machine is over the size limits") for g in vf.GATES[1:]]


def test_weights_that_are_not_integers_fail_the_size_gate(host, machines):
    def build():
        c1, c2 = COPY_SPEC["build"]()
        return c1, {**c2, "out": (c2["out"][0], c2["out"][1] * 0.5, c2["out"][2])}

    register(host, machines, spec={**COPY_SPEC, "build": build}, cases=[])
    detail = verify(host, machines).gate("size").detail
    assert detail.endswith("too big or not exact: weights or biases that are not integers (every wire must carry a small integer, exactly)")


def test_a_missing_or_broken_folder_fails_without_a_fingerprint(host, machines):
    register(host, machines)
    verdict = verify(host, machines, name="other")
    assert (verdict.passed, verdict.fingerprint, verdict.machine) == (False, None, None)
    assert [g.name for g in verdict.gates] == ["files"]
    assert "no machine named 'other'" in verdict.gates[0].detail
    (machines / "copy" / "spec.json").write_text("{")
    assert verify(host, machines).gates[0].detail.startswith("copy/spec.json is not valid JSON")


def test_verdict_passes_only_when_every_gate_ran_and_passed():
    gates = [vf.Gate(g, passed=True, detail="ok") for g in vf.GATES]
    assert vf.Verdict("m", "f", gates).passed
    assert not vf.Verdict("m", "f", gates[:-1]).passed
    assert not vf.Verdict("m", "f", [*gates[:-1], vf.Gate("silence", passed=False, detail="no")]).passed
    assert vf.Verdict("m", None, gates).summary().splitlines()[0] == "verify m: PASSED"


# --- the neutral corpus and the backend ------------------------------------------------------------------------------
def test_neutral_texts_mix_chat_transcripts_dspy_fields_and_prose():
    class ChatTok:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages, tokenize, **kwargs):
            assert tokenize is False
            return f"CHAT {messages[0]['content']} | {messages[1]['content']} | {kwargs}"

    texts = vf.neutral_texts(ChatTok(), {"enable_thinking": False})
    assert len(texts) == len(vf.QUESTIONS) * len(vf.ANSWERS) == 300
    assert texts[0] == f"CHAT {vf.QUESTIONS[0]} | {vf.ANSWERS[0]} | {{'enable_thinking': False}}"
    assert texts[1] == f"[[ ## question ## ]]\n{vf.QUESTIONS[0]}\n\n[[ ## answer ## ]]\n{vf.ANSWERS[1]}\n\n[[ ## completed ## ]]"
    assert texts[2] == f"{vf.QUESTIONS[0]}\n{vf.ANSWERS[2]}"
    no_template = vf.neutral_texts(object())
    assert no_template[0] == f"{vf.QUESTIONS[0]}\n{vf.ANSWERS[0]}"


def test_the_neutral_corpus_has_no_digits_or_arithmetic():
    text = " ".join(vf.QUESTIONS + vf.ANSWERS)
    assert not any(c.isdigit() for c in text)
    assert not set("=+*/×÷<>") & set(text)


def test_verify_on_backend_detaches_the_backends_implants_and_attaches_them_again(tiny_dir, tmp_path):
    from dspy_implant import ImplantBackend

    backend = ImplantBackend(str(tiny_dir), device="cpu", dtype="float32", temperature=0.0, max_tokens=4, cache_dir=False)
    machines = tmp_path / "work" / "machines"
    wk.MachineAPI(backend.tokenizer, machines.parent).register_machine("copy", COPY_SPEC, copy_ref, CASES)
    assert vf.verify_on_backend(backend, machines, "copy", limits=FEW).passed  # nothing attached: nothing to detach
    assert backend._implants is None
    backend.set_implants(["copy"])
    attached = backend._implants
    verdict = vf.verify_on_backend(backend, machines, "copy", limits=FEW)
    assert verdict.passed, verdict.summary()
    assert backend.implants == ("copy",)
    assert backend._implants is not attached
    assert backend._implants.nets == attached.nets
    assert [(w.machine, w.token) for w in backend.generate("a x").writes][:2] == [("copy", "a"), ("copy", "z")]  # attached again


# --- what the verifier leaves behind --------------------------------------------------------------------------------
def test_a_passing_machine_stays_attachable_and_a_failing_one_does_not(host, machines):
    from dspy_implant.registry import resolve_machines

    register(host, machines)
    assert verify(host, machines).passed
    assert resolve_machines(["copy"]) == ("copy",)
    passing = mf.SPECS["copy"]
    spec, reference = fires_on_a()
    register(host, machines, name="loud", spec=spec, reference=reference, cases=["a", "b a", "c a", "b", "x", "a b"])
    assert not verify(host, machines, name="loud").passed
    assert "loud" not in mf.SPECS
    with pytest.raises(ValueError, match="unknown machine 'loud'"):
        resolve_machines(["loud"])
    register(host, machines, reference=lambda context: "b z" if context.endswith("a x") else copy_ref(context))  # a new, wrong copy
    mf.SPECS["copy"] = passing  # (register() cleared it: the kernel is another process, the host still has the verified copy)
    assert not verify(host, machines).passed
    assert mf.SPECS["copy"] is passing  # the version that passed before is back


def test_specs_are_restored_when_a_gate_raises(host, machines, monkeypatch):
    register(host, machines)

    def boom(*args, **kwargs):
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(vf, "_silence", boom)
    with pytest.raises(OSError, match="disk full"):
        verify(host, machines)
    assert "copy" not in mf.SPECS


def test_the_reader_gate_checks_the_whole_vocabulary_itself(host, machines, monkeypatch):
    """micromachines checks its reader with assert, which python -O strips: the gate must catch a bad reader on its own."""
    register(host, machines)
    build = implants_mod.build_machine

    def sloppy(*args, **kwargs):
        net = build(*args, **kwargs)
        net.reader_b[0] += 100.0  # symbol A now reads 1 on every token
        return net

    monkeypatch.setattr(implants_mod, "build_machine", sloppy)
    verdict = verify(host, machines)
    gate = verdict.gate("reader")
    assert not gate.passed
    assert gate.detail.startswith("the host cannot read the symbols exactly: token '<unk>' (id 0) reads as symbol A = 1, not 0; ")
    assert gate.detail.endswith(" wrong flags in all")
    assert verdict.gate("head") is None
    assert "copy" not in mf.SPECS


@pytest.mark.parametrize("texts", [[], [""]])
def test_an_empty_corpus_fails_silence(host, machines, texts):
    register(host, machines)
    gate = verify(host, machines, texts=texts).gate("silence")
    assert (gate.passed, gate.detail) == (False, "no neutral text to check silence on")
    assert "copy" not in mf.SPECS
    assert vf.spliced([], [5], per_symbol=3) == []

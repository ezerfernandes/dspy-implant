"""Checks a writer-built machine must pass before it can be attached to the host.

The checks run on the host, outside the writer's sandbox, on the machine folder the writer's kernel wrote
(`machine_files.read_machine`: data only, links refused). None of them runs the writer's code.

* **size**: caps on ReLU units, nonzero weights and weight magnitude, and integer weights. The circuits are meant to
  carry small integers exactly in float32, like every library machine.
* **exactness**: the compiled circuit, run without the host (`machine_files.Simulator`), writes what the writer's
  reference function said for every case in cases.json. The reference ran in the sandbox at registration. The cases
  must include enough contexts where the machine writes and where it stays silent.
* **reader**: every symbol is read exactly on the host's whole vocabulary (`micromachines.make_reader`).
* **head**: through the host's real norm and LM head, each write wins the argmax with a positive margin (`check_head`).
* **silence**: on a neutral corpus of chat texts with no trigger, the machine's write is exactly zero at every position,
  and on a sample of them the host's logits with the machine attached are bit-identical to the plain host's
  (check 2 of micromachines' demo.py). Generic chat may contain none of a machine's tokens, so the corpus is extended
  with texts where each of its symbol tokens is spliced in alone, between ordinary words; the gate reports how many
  positions the machine read as one of its symbols.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from dspy_implant import machine_files as mf
from dspy_implant.implants import DEFAULT_GAIN

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

GATES = ("size", "exactness", "reader", "head", "silence")
SHOWN = 5  # failing examples a gate lists

# A neutral corpus: everyday chat with no digits, arithmetic or code. Combined into a few hundred texts by `neutral_texts`.
QUESTIONS = (
    "What should I pack for a weekend trip to the mountains?",
    "Can you suggest a name for a small bakery?",
    "How do I keep basil fresh after buying it?",
    "Write a short note thanking a neighbor for watering my plants.",
    "What is a good way to start learning to paint?",
    "Why do cats like sitting in boxes?",
    "Give me some tips for a calm morning routine.",
    "What does a librarian do during a typical day?",
    "How can I make my small apartment feel brighter?",
    "Describe the smell of rain in a few words.",
    "What are some kind things to say to a friend who feels sad?",
    "Which questions should I ask before adopting a dog?",
    "How do bees find their way back to the hive?",
    "Suggest a quiet hobby for a rainy afternoon.",
    "What is the difference between a lake and a pond?",
    "How should I prepare for a job interview at a museum?",
    "Can you explain why leaves change color in autumn?",
    "Write a polite reply declining a dinner invitation.",
    "What makes a good bedtime story for children?",
    "How do I clean an old wooden table without damaging it?",
)
ANSWERS = (
    "Sure. Bring warm layers, sturdy shoes, a rain jacket and a small first aid kit.",
    "You could call it Morning Crumb, The Warm Oven or Golden Loaf.",
    "Trim the stems, put them in a glass of water and keep it on the counter, away from the cold.",
    "Thank you so much for looking after my plants while I was away. They look happier than ever!",
    "Start with simple shapes and a few colors, and paint something you can see from your window.",
    "Boxes feel safe and snug, and they let a cat watch the room without being seen.",
    "Wake up slowly, open the curtains, drink some water and take a short walk before checking messages.",
    "A librarian helps visitors find books, organizes the shelves and plans reading events.",
    "Use light curtains, add a mirror across from the window and choose pale colors for the walls.",
    "Fresh, earthy and a little sweet, like wet stones and green grass.",
    "Tell them you are there for them, that their feelings make sense and that they do not have to explain.",
    "Ask about the dog's temperament, its health, how much exercise it needs and who will care for it.",
    "Bees remember landmarks, follow the position of the sun and use scent to find their way home.",
    "Try knitting, sketching, a jigsaw puzzle or reading a long novel with a cup of tea.",
    "A lake is usually larger and deeper, while a pond is small enough for sunlight to reach the bottom.",
)


@dataclass(frozen=True)
class Limits:
    """What a writer-built machine may be. The defaults admit a calculator-sized machine (calc_s4: about 46k units)."""

    max_units: int = 50_000
    max_nonzero_weights: int = 2_500_000
    max_abs_weight: float = 2.0**20  # calc_s4's largest weight is 2**19; float32 is exact on integers up to 2**24
    min_firing_cases: int = mf.MIN_FIRING_CASES
    min_silent_cases: int = mf.MIN_SILENT_CASES
    max_steps: int = mf.DEFAULT_MAX_STEPS
    logit_texts: int = 16  # texts whose full logits are compared with the plain host's (half of them with a spliced symbol)
    spliced_per_symbol: int = 3  # neutral texts that get each symbol token spliced in, alone among ordinary words


@dataclass
class Gate:
    """The result of one check. `examples` lists what failed (at most SHOWN)."""

    name: str
    passed: bool
    detail: str
    examples: list[str] = field(default_factory=list)


@dataclass
class Verdict:
    """The verifier's result for one machine. It passes only if every gate in GATES ran and passed.

    `machine` is the folder exactly as it was read and checked (None if it could not be read): what a passing verdict
    installed in SPECS, and what should be saved, whatever the folder holds later.
    """

    name: str
    fingerprint: str | None
    gates: list[Gate]
    machine: mf.LoadedMachine | None = field(default=None, repr=False, compare=False)

    @property
    def passed(self) -> bool:
        """Whether every gate ran and passed."""
        ran = {g.name: g.passed for g in self.gates}
        return all(ran.get(g, False) for g in GATES)

    def gate(self, name: str) -> Gate | None:
        """Return the gate called `name`, or None if it did not run."""
        return next((g for g in self.gates if g.name == name), None)

    def summary(self) -> str:
        """Return a short report for the writer: one line per gate, with failing examples."""
        head = f"verify {self.name}: {'PASSED' if self.passed else 'FAILED'}"
        if self.fingerprint:
            head += f" (fingerprint {self.fingerprint[:12]})"
        lines = [head]
        for g in self.gates:
            lines.append(f"  {g.name}: {'ok' if g.passed else 'FAILED'}: {g.detail}")
            lines += [f"    {e}" for e in g.examples]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return the verdict as JSON-ready data."""
        return {"name": self.name, "passed": self.passed, "fingerprint": self.fingerprint,
                "gates": [{"name": g.name, "passed": g.passed, "detail": g.detail, "examples": g.examples} for g in self.gates]}


def neutral_texts(tok: Any, chat_template_kwargs: Mapping[str, Any] | None = None) -> list[str]:
    """Return the neutral corpus: every question with every answer, as chat transcripts, DSPy ChatAdapter fields or prose."""
    texts = []
    for i, q in enumerate(QUESTIONS):
        for j, a in enumerate(ANSWERS):
            style = (i + j) % 3
            if style == 0 and getattr(tok, "chat_template", None):
                messages = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
                texts.append(tok.apply_chat_template(messages, tokenize=False, **dict(chat_template_kwargs or {})))
            elif style == 1:
                texts.append(f"[[ ## question ## ]]\n{q}\n\n[[ ## answer ## ]]\n{a}\n\n[[ ## completed ## ]]")
            else:
                texts.append(f"{q}\n{a}")
    return texts


# --- the gates -----------------------------------------------------------------------------------------------------
def _size(m: mf.LoadedMachine, limits: Limits) -> Gate:
    stats = [mf.circuit_stats(m.stack1), mf.circuit_stats(m.stack2)]
    units = sum(s["units"] for s in stats)
    nonzero = sum(s["nonzero_weights"] for s in stats)
    arrays = [a for c in (m.stack1, m.stack2) for _, w, b in [*c["layers"], c["out"]] for a in (w, b)]
    biggest = max((float(np.abs(a).max()) for a in arrays if a.size), default=0.0)
    integer = all(np.array_equal(a, np.round(a)) for a in arrays)
    problems = []
    if units > limits.max_units:
        problems.append(f"{units:,} ReLU units (limit {limits.max_units:,})")
    if nonzero > limits.max_nonzero_weights:
        problems.append(f"{nonzero:,} nonzero weights (limit {limits.max_nonzero_weights:,})")
    if biggest > limits.max_abs_weight:
        problems.append(f"a weight of magnitude {biggest:g} (limit {limits.max_abs_weight:g})")
    if not integer:
        problems.append("weights or biases that are not integers (every wire must carry a small integer, exactly)")
    detail = f"{units:,} ReLU units, {nonzero:,} nonzero weights, largest |weight| {biggest:g}"
    return Gate("size", not problems, detail if not problems else f"{detail}; too big or not exact: {'; '.join(problems)}")


def _exactness(m: mf.LoadedMachine, tok: Any, limits: Limits) -> Gate:
    firing = sum(bool(c["expected"]) for c in m.cases)
    silent = len(m.cases) - firing
    counts = f"{len(m.cases)} cases ({firing} where it writes, {silent} where it stays silent)"
    if firing < limits.min_firing_cases or silent < limits.min_silent_cases:
        detail = (f"{counts}; at least {limits.min_firing_cases} where it writes and {limits.min_silent_cases} where it stays silent "
                  "are needed: pass them as register_machine(..., cases=[...])")
        return Gate("exactness", passed=False, detail=detail)
    try:
        sim = mf.Simulator(m.name, mf.token_ids(tok, m.data))
    except mf.MachineError as e:  # the host's tokenizer splits a symbol's text
        return Gate("exactness", passed=False, detail=str(e))
    wrong = []
    for case in m.cases:
        written, error = sim.run(mf.encode(tok, case["context"]), limits.max_steps)
        output = tok.decode(written)
        if error is not None:
            wrong.append(f"{case['context']!r}: {error}")
        elif output != case["expected"]:
            wrong.append(f"{case['context']!r} -> {output!r} (reference: {case['expected']!r})")
    if wrong:
        return Gate("exactness", passed=False, detail=f"{counts}; {len(wrong)} wrong", examples=wrong[:SHOWN])
    return Gate("exactness", passed=True, detail=f"{counts}; all match the reference")


def _reader_problem(net: Any, model: Any, tok: Any, syms: Sequence[str], ids: Mapping[str, list[int]]) -> str | None:
    """Check the built reader on the host's whole vocabulary, through the machine's own `symbols()`. None if it is exact.

    micromachines' make_reader checks this with `assert`, which `python -O` strips, so the gate checks it again here.
    """
    import torch

    with torch.no_grad():
        got = net.symbols(model.get_input_embeddings().weight.detach())
    want = torch.zeros_like(got)
    for j, s in enumerate(syms):
        want[ids[s], j] = 1
    if torch.equal(got, want):
        return None
    bad = torch.nonzero(got != want)
    t, j = bad[0].tolist()
    more = f"; {len(bad):,} wrong flags in all" if len(bad) > 1 else ""
    return f"token {tok.decode([t])!r} (id {t}) reads as symbol {syms[j]} = {float(got[t, j]):g}, not {float(want[t, j]):g}{more}"


def _link(m: mf.LoadedMachine, model: Any, tok: Any, *, host_key: str, cache_dir: Path | None, gain: float) -> tuple[list[Gate], Any]:
    """Build the machine against the host: the reader gate, then the head gate. Returns (gates, the built machine or None)."""
    from micromachines import first

    from dspy_implant import implants

    try:
        ids = mf.token_ids(tok, m.data)
    except mf.MachineError as e:
        return [Gate("reader", passed=False, detail=str(e))], None
    exact = Gate("reader", passed=True, detail="every symbol is read exactly on the host's whole vocabulary")
    try:
        net = implants.build_machine(model, tok, m.name, gain=gain, host_key=host_key, cache_dir=cache_dir)
    except (AssertionError, ZeroDivisionError) as e:  # make_reader: a symbol is not separable, or the reader is not exact
        return [Gate("reader", passed=False, detail=f"the host cannot read the symbols exactly: {e}")], None
    except RuntimeError as e:  # check_head: a write does not win the argmax (make_reader's own assert passed before it)
        reader = exact if __debug__ else Gate("reader", passed=False, detail="not checked: the head check failed first")
        return [reader, Gate("head", passed=False, detail=str(e))], None
    problem = _reader_problem(net, model, tok, m.data["syms"], ids)
    if problem is not None:
        return [Gate("reader", passed=False, detail=f"the host cannot read the symbols exactly: {problem}")], None
    margins = implants.check_head(model, net, [first(ids[o]) for o in m.data["out"]])
    worst = min(margins, key=margins.get)
    return [exact, Gate("head", passed=True, detail=f"every write wins the host's argmax; worst margin {margins[worst]:.3g} ({worst})")], net


def spliced(sequences: Sequence[list[int]], symbol_ids: Sequence[int], per_symbol: int) -> list[tuple[int, int, list[int]]]:
    """For each symbol token, `per_symbol` corpus texts with that one token spliced in. Returns (text index, position, ids).

    The token goes at the first position from the middle of the text where neither neighbour is a symbol token, so it
    stands alone among ordinary words: a non-trigger arrangement for a machine that reads a pattern of symbols.
    """
    banned = set(symbol_ids)
    out: list[tuple[int, int, list[int]]] = []
    if not sequences:
        return out
    for k, sid in enumerate(symbol_ids):
        for r in range(per_symbol):
            i = (k * per_symbol + r) % len(sequences)
            seq = sequences[i]
            half = len(seq) // 2
            alone = (p for p in [*range(half, len(seq) + 1), *range(half)]
                     if (p == 0 or seq[p - 1] not in banned) and (p == len(seq) or seq[p] not in banned))
            p = next(alone, None)
            if p is not None:
                out.append((i, p, [*seq[:p], sid, *seq[p:]]))
    return out


def _silence(m: mf.LoadedMachine, net: Any, model: Any, tok: Any, texts: Sequence[str], limits: Limits) -> Gate:
    import torch

    from dspy_implant.implants import ImplantSet

    corpus = [mf.encode(tok, t) for t in texts]
    if not any(corpus):
        return Gate("silence", passed=False, detail="no neutral text to check silence on")
    symbol_ids = sorted({t for s in m.data["syms"] for t in mf.token_ids(tok, m.data)[s]})
    extra = spliced(corpus, symbol_ids, limits.spliced_per_symbol)
    runs = [(f"text {i}", ids) for i, ids in enumerate(corpus)]
    runs += [(f"text {i} with {tok.decode([ids[p]])!r} spliced in at token {p}", ids) for i, p, ids in extra]
    fires, tokens, covered = [], 0, 0
    embed = model.get_input_embeddings()
    device = embed.weight.device
    with torch.no_grad():
        for label, seq in runs:
            emb = embed(torch.tensor([seq], device=device))
            tokens += len(seq)
            covered += int((net.symbols(emb)[0] > 0).any(-1).sum())
            e, _ = net.emit(emb)
            write = (e @ net.out_dirs) * net.gain
            fires += [f"{label}, after {tok.decode(seq[max(0, pos - 7) : pos + 1])!r}: writes {m.data['out'][int(e[0, pos].argmax())]}"
                      for pos in torch.nonzero(write[0].abs().sum(-1) > 0)[:, 0].tolist()]
        texts_seen = f"{len(corpus)} neutral texts and {len(extra)} with one of its symbol tokens spliced in"
        if fires:
            return Gate("silence", passed=False, detail=f"it writes {len(fires)} times on {texts_seen}", examples=fires[:SHOWN])
        half = runs[len(corpus) :][: limits.logit_texts // 2]
        sample = half + runs[: len(corpus)][: limits.logit_texts - len(half)]
        differ = []
        for label, seq in sample:
            ids = torch.tensor([seq], device=device)
            plain = model(input_ids=ids).logits
            attached = ImplantSet(model, {m.name: net})
            try:
                implanted = model(input_ids=ids).logits
            finally:
                attached.detach()
            if not torch.equal(plain, implanted):
                differ.append(f"{label}: the logits differ from the plain host's")
    if differ:
        return Gate("silence", passed=False, detail="its write is zero, but the host's logits change", examples=differ[:SHOWN])
    detail = (f"no write on {texts_seen} ({tokens:,} tokens, {covered:,} of them read as one of its symbols); "
              f"logits bit-identical on {len(sample)} of them")
    return Gate("silence", passed=True, detail=detail)


def verify_machine(machines_dir: str | Path, name: str, *, model: Any, tok: Any, host_key: str, cache_dir: Path | None = None,
                   gain: float = DEFAULT_GAIN, limits: Limits | None = None, texts: Sequence[str] | None = None,
                   chat_template_kwargs: Mapping[str, Any] | None = None) -> Verdict:
    """Run every gate on machine `name` in `machines_dir` against the plain host `model` (no implants attached).

    `texts` is the neutral corpus (default: `neutral_texts(tok, chat_template_kwargs)`). A machine that passes stays in
    `micromachines.SPECS` under its name, so it can be attached like a library machine. A machine that fails leaves
    SPECS as it was. The host's write directions are solved once per set of output tokens and cached under `cache_dir`.
    """
    limits = limits or Limits()
    try:
        m = mf.read_machine(machines_dir, name)
    except mf.MachineError as e:
        return Verdict(name, None, [Gate("files", passed=False, detail=str(e))])
    previous = mf.SPECS.get(name)
    mf.install(name, m.data, m.stack1, m.stack2)
    passed = False
    try:
        gates = [_size(m, limits)]
        if not gates[0].passed:
            not_run = [Gate(g, passed=False, detail="not run: the machine is over the size limits") for g in GATES[1:]]
            return Verdict(name, m.fingerprint, [*gates, *not_run], m)
        gates.append(_exactness(m, tok, limits))
        linked, net = _link(m, model, tok, host_key=host_key, cache_dir=cache_dir, gain=gain)
        gates += linked
        if net is not None:
            corpus = list(texts) if texts is not None else neutral_texts(tok, chat_template_kwargs)
            gates.append(_silence(m, net, model, tok, corpus, limits))
        verdict = Verdict(name, m.fingerprint, gates, m)
        passed = verdict.passed
        return verdict
    finally:
        if not passed:  # an unverified machine must not stay attachable by name
            if previous is None:
                mf.SPECS.pop(name, None)
            else:
                mf.SPECS[name] = previous


@contextlib.contextmanager
def _plain_host(backend: Any) -> Iterator[None]:
    """Detach the backend's implants while the verifier compares against the plain host, then attach them again."""
    from dspy_implant.implants import ImplantSet

    with backend._lock:  # noqa: SLF001 (the same pattern as ImplantBackend._auto_veto)
        current = backend._implants  # noqa: SLF001
        if current is not None:
            current.detach()
        try:
            yield
        finally:
            if current is not None:
                backend._implants = ImplantSet(backend.model, current.nets)  # noqa: SLF001


def verify_on_backend(backend: Any, machines_dir: str | Path, name: str, **kwargs: Any) -> Verdict:
    """Return `verify_machine` against an ImplantBackend's host. Its own implants are detached while the checks run."""
    with _plain_host(backend):
        return verify_machine(machines_dir, name, model=backend.model, tok=backend.tokenizer, host_key=backend.cache_key,
                              cache_dir=backend.cache_dir, gain=backend.gain, chat_template_kwargs=backend.chat_template_kwargs, **kwargs)

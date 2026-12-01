"""Shared helpers for the v0.3 GRPO spike (throwaway, kept as run; see docs/notes/rl-grpo-spike.md).

Run the scripts with the spike venv (trl + peft on top of the project's pins) and the repo's `src` on the path:

    PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s1_hooks.py

Import this module before torch: it sets MKL_CBWR (bit-reproducible CPU BLAS) and caps the threads at 8, the share of
the dev box the v0.3 team may use (COORDINATION.md). A watchdog thread kills the process above 12 GB RSS.
"""

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

torch.set_num_threads(8)

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen3-0.6B"
MACHINE = "calc_s4"
RSS_LIMIT_GB = 12.0


# --- process guards -------------------------------------------------------------------
def rss_gb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB on Linux


def start_watchdog(limit_gb: float = RSS_LIMIT_GB) -> None:
    def watch():
        while True:
            if rss_gb() > limit_gb:
                print(f"WATCHDOG: RSS {rss_gb():.1f} GB > {limit_gb} GB, exiting", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.2)

    threading.Thread(target=watch, daemon=True).start()


def save(name: str, obj) -> Path:
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(obj, indent=1, default=str))
    print(f"wrote {path}", flush=True)
    return path


# --- host, program, prompts, reward ----------------------------------------------------------
def load_backend(max_tokens: int = 96, implants=(MACHINE,)):
    from dspy_implant import ImplantBackend

    return ImplantBackend(MODEL, implants=list(implants), device="cpu", max_tokens=max_tokens)


def make_program():
    """dspy.ChainOfThought("question -> answer") with the scripted (GEPA-like) instruction, and its ChatAdapter."""
    import dspy

    from dspy_implant.arithmetic import SCRIPTED_INSTRUCTION

    program = dspy.ChainOfThought("question -> answer")
    program.predict.signature = program.predict.signature.with_instructions(SCRIPTED_INSTRUCTION)
    return program, dspy.ChatAdapter()


class _CaptureBackend:
    """Stands in for the backend under dspy-wsp's BackendEngine: records the rendered prompt, returns a fixed reply."""

    split_thinking = False
    model_id = "capture"

    def __init__(self, backend, reply: str) -> None:
        self.backend, self.reply, self.prompts = backend, reply, []

    def render_chat(self, msgs, **kw):
        return self.backend.render_chat(msgs, **kw)

    def generate(self, prompt, **kw):
        from dspy_wsp.backends.base import LMCall

        self.prompts.append(prompt)
        return LMCall(prompt=prompt, completion=self.reply, finish_reason="stop", input_tokens=0, output_tokens=0)


def _run_on(backend, program, adapter, reply: str, inputs: dict):
    """Run `program` on a capturing engine (dspy-wsp's BackendEngine.complete, so the rendering is the real one) whose
    every call returns `reply`. Returns (prediction or None if the program raised, the captured prompts)."""
    import dspy
    from dspy_wsp.backends.base import BackendEngine

    cap = _CaptureBackend(backend, reply)
    with dspy.context(lm=dspy.LM("capture/prompt", engine=BackendEngine(cap), cache=False), adapter=adapter):
        try:
            pred = program(**inputs)
        except Exception:  # noqa: BLE001 - an unparseable reply: ChatAdapter fell back to JSONAdapter, which raised
            pred = None
    return pred, cap.prompts


def render_prompt(backend, program, adapter, question: str) -> str:
    """The prompt string the program's single predictor sends for `question` (its first call)."""
    return _run_on(backend, program, adapter, "", {"question": question})[1][0]


def score(backend, program, adapter, example, completion: str) -> float:
    """Replay `completion` as the predictor's reply through the program itself, then the arithmetic metric.

    The program parses it exactly as at inference (ChatAdapter, DSPy 3.5's `plan` field for ChainOfThought's
    reasoning, the JSONAdapter fallback); a completion it cannot parse scores 0.
    """
    from dspy_implant.arithmetic import metric

    pred, _ = _run_on(backend, program, adapter, completion, example.inputs().toDict())
    return 0.0 if pred is None else float(metric(example, pred).score)


# --- the implant hook under TRL ------------------------------------------------------------------
def _start(kwargs, args) -> int:
    cache_position = kwargs.get("cache_position")
    past = kwargs.get("past_key_values")
    if cache_position is not None:
        return int(cache_position[0])
    if past is not None:
        return past.get_seq_length()
    return 0


class MaskAwareImplants:
    """Two extra pre-hooks around an ImplantBackend's ImplantSet, for code that calls the HF model directly (TRL).

    * `model.model` (prepended, so it runs before ImplantSet._drive): on a pass with no cached tokens and an
      attention_mask with zeros, set the set's `_row_lens` so each machine reads a row from its first real token, as
      ImplantBackend's own batched generation does inside `recording()`. Right padding after a row's tokens needs no
      care: a machine is causal, so it cannot change the writes at earlier positions.
    * `model.model.norm` (prepended, so it runs before ImplantSet._add consumes the write): while `counting` (or, with
      `count_generate`, on every pass with a KV cache, i.e. inside model.generate), record (row, step) for every row
      whose newest position got a nonzero write. Step 0 is the prompt pass (it decides completion token 0), step k the
      k-th decode pass.
    """

    def __init__(self, backend, *, mask_aware: bool = True, count_generate: bool = False) -> None:
        self.backend = backend
        self.mask_aware = mask_aware
        self.counting = False
        self.count_generate = count_generate  # count on every pass that has a KV cache (model.generate), not the loss pass
        self.fires: list[tuple[int, int]] = []
        self.generate_passes = 0
        self._step = 0
        self._cached = False
        self._handles = [
            backend.model.model.register_forward_pre_hook(self._rows, with_kwargs=True, prepend=True),
            backend.model.model.norm.register_forward_pre_hook(self._count, prepend=True),
        ]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _rows(self, module, args, kwargs):
        iset = self.backend._implants
        if iset is None:
            return
        start = _start(kwargs, args)
        self._step = 0 if start == 0 else self._step + 1
        self._cached = kwargs.get("past_key_values") is not None
        self.generate_passes += self._cached
        if start != 0 or iset._log is not None:  # a decode step, or ImplantBackend's own recording() already set it
            return
        mask = kwargs.get("attention_mask")
        if self.mask_aware and mask is not None and mask.dim() == 2 and not bool(mask.all()):
            first = mask.long().argmax(1)  # index of each row's first real token (left padding)
            iset._row_lens = (mask.shape[1] - first).tolist()
        else:
            iset._row_lens = None

    def _count(self, module, args):
        iset = self.backend._implants
        if not (self.counting or (self.count_generate and self._cached)) or iset is None or iset.pending is None:
            return
        fired = iset.pending[:, -1].abs().sum(-1) > 0
        self.fires.extend((int(r), self._step) for r in torch.nonzero(fired)[:, 0].tolist())

    def generate(self, model, **kw):
        """model.generate(**kw) with fire counting on; returns (output, fires, seconds)."""
        self.fires, self.counting = [], True
        t0 = time.perf_counter()
        try:
            out = model.generate(**kw)
        finally:
            self.counting = False
        return out, list(self.fires), time.perf_counter() - t0


# --- calculator exactness ------------------------------------------------------------------
EXPR = re.compile(r"(-?\d+(?:\.\d+)?)\s*([-+*/×x÷−])\s*(-?\d+(?:\.\d+)?)\s*=\s*$")


def _value(a: str, op: str, b: str):
    x, y = Fraction(a), Fraction(b)
    if op in "+":
        return x + y
    if op in "-−":
        return x - y
    if op in "*×x":
        return x * y
    return x / y if y else None


def write_runs(call) -> list[tuple[int, str]]:
    """The implant's writes grouped into runs of consecutive completion tokens: (first offset, digits written)."""
    runs: list[list] = []
    for w in call.writes:
        if runs and w.offset == runs[-1][2] + 1:
            runs[-1][1].append(w)
            runs[-1][2] = w.offset
        else:
            runs.append([w.offset, [w], w.offset])
    return [(o, "".join(w.token for w in ws if w.symbol not in ("OS", "OE")).strip()) for o, ws, _ in runs]


def exactness(call, tokenizer) -> list[dict]:
    """For each write run: the expression the implant read (from the text before it), what it wrote, and whether exact."""
    ids = tokenizer(call.completion, add_special_tokens=False)["input_ids"]
    out = []
    for offset, digits in write_runs(call):
        before = tokenizer.decode(ids[:offset]) if offset <= len(ids) else call.completion
        m = EXPR.search(before)
        rec = {"offset": offset, "written": digits, "expr": m.group(0).strip() if m else None, "exact": None}
        if m and digits:
            want = _value(m.group(1), m.group(2), m.group(3))
            try:
                rec["exact"] = want is not None and Fraction(digits) == want
            except ValueError:
                rec["exact"] = False
        out.append(rec)
    return out


def greedy_eval(backend, program, adapter, examples, *, max_tokens: int) -> dict:
    """Greedy-decode `examples` in one batch with the implants attached; accuracy, fired share, calc exactness."""
    prompts = [render_prompt(backend, program, adapter, ex.question) for ex in examples]
    t0 = time.perf_counter()
    calls = backend.generate_batch(prompts, max_tokens=max_tokens)
    secs = time.perf_counter() - t0
    items = []
    for ex, call in zip(examples, calls, strict=True):
        items.append({"question": ex.question, "gold": ex.answer, "completion": call.completion, "finish": call.finish_reason,
                      "score": score(backend, program, adapter, ex, call.completion), "fired": call.fired,
                      "runs": exactness(call, backend.tokenizer), "tokens": call.output_tokens})
    runs = [r for it in items for r in it["runs"]]
    checked = [r for r in runs if r["exact"] is not None]
    n_tok = sum(it["tokens"] for it in items)
    return {"n": len(items), "accuracy": sum(it["score"] for it in items) / len(items),
            "fired_share": sum(it["fired"] for it in items) / len(items), "write_runs": len(runs),
            "exact_runs": sum(bool(r["exact"]) for r in checked), "checked_runs": len(checked),
            "truncated": sum(it["finish"] == "length" for it in items), "seconds": secs, "tokens": n_tok,
            "tok_per_s": n_tok / secs, "items": items}

"""Shared helpers for the Qwen3-0.6B chat spike (throwaway; see docs/notes/spike-qwen3-chat.md).

Import this module before torch so MKL_CBWR is set first: the PyPI torch wheel's MKL is not bitwise reproducible
between calls by default, and the bit-identity checks need it to be.
"""

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import micromachines.machine as mm  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)


def load(model_id="Qwen/Qwen3-0.6B", device="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


# ---- disk cache for the two solved pieces of attach() (the circuits themselves are cheap to build) ----
_orig_out_dirs, _orig_reader = mm.make_out_dirs, mm.make_reader


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def enable_build_cache(model_id):
    """Cache make_out_dirs and make_reader results under out/cache so repeated attach() calls are fast."""
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)

    def out_dirs(model, out_ids, steps=3000):
        f = cache / f"dirs-{_key(model_id, list(out_ids), steps)}.pt"
        if f.exists():
            return torch.load(f)
        t0 = time.time()
        d = _orig_out_dirs(model, out_ids, steps)
        print(f"  [build] make_out_dirs({len(out_ids)} tokens): {time.time() - t0:.0f}s", flush=True)
        torch.save(d, f)
        return d

    def reader(E, ids, syms):
        f = cache / f"reader-{_key(model_id, ids, list(syms))}.pt"
        if f.exists():
            return torch.load(f)
        t0 = time.time()
        r = _orig_reader(E, ids, syms)
        print(f"  [build] make_reader({len(syms)} symbols): {time.time() - t0:.0f}s", flush=True)
        torch.save(r, f)
        return r

    mm.make_out_dirs, mm.make_reader = out_dirs, reader


def attach(model, tok, machines, model_id="Qwen/Qwen3-0.6B", **kw):
    """micromachines.attach with the build cache on; returns (Attached, seconds)."""
    enable_build_cache(model_id)
    t0 = time.time()
    a = mm.attach(model, tok, machines=machines, **kw)
    return a, time.time() - t0


def chat_prompt(tok, question, signature="question -> answer"):
    """The prompt dspy.ChainOfThought(signature) sends through ChatAdapter, rendered as dspy-wsp's BackendEngine does
    (system + user messages, chat template with thinking off, generation prompt added)."""
    import dspy

    p = dspy.ChatAdapter().format(dspy.ChainOfThought(signature).predict.signature, demos=[], inputs={"question": question})
    system = p.system if isinstance(p.system, str) else "".join(getattr(x, "text", "") or "" for x in p.system)
    msgs = [{"role": "system", "content": system}] + [{"role": m.role, "content": m.text or ""} for m in p.messages]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


# ---- decoding --------------------------------------------------------------------------------------------------
def eos_ids(model, tok):
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


@torch.no_grad()
def greedy(model, tok, ids, net=None, max_new=256, stop_ids=(), stop_text=()):
    """Greedy KV-cache decode of a (B=1) prompt; the implant is primed on the prompt and stepped on each new token.
    Returns (tokens, per-step logits, written flags). As micromachines demo.py greedy()."""
    if net is not None:
        net.prime(ids)
    o = model.model(input_ids=ids, use_cache=True)
    past = o.past_key_values
    toks, logits, written = [], [], []
    wrote = net is not None and bool((net.pending[:, -1] != 0).any())
    for _ in range(max_new):
        lg = model.lm_head(o.last_hidden_state[:, -1]).float()
        logits.append(lg[0])
        nxt = lg.argmax(-1)
        toks.append(nxt.item())
        written.append(wrote)
        if toks[-1] in stop_ids or any(s in tok.decode(toks) for s in stop_text):
            break
        if net is not None:
            net.step(nxt)
            wrote = bool((net.pending != 0).any())
        o = model.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
        past = o.past_key_values
    return toks, logits, written


def show(tok, toks, written):
    """Decode with implant-written tokens in [brackets]."""
    return "".join(f"[{tok.decode([t])}]" if w else tok.decode([t]) for t, w in zip(toks, written))


@torch.no_grad()
def fires(net, model, ids):
    """Teacher-forced: the positions whose next token the attached machines would write (any nonzero write)."""
    net.prime(ids, full=True)
    w = net.pending[0]
    net.pending = None
    return [int(i) for i in torch.nonzero(w.abs().sum(-1) > 0)[:, 0]]


def parse_number(s):
    """The last number in an answer (answers often restate the question, e.g. '582 × 193 = 112326'). The model writes
    thousands as '464,280' or '464, 280', and with the veto the calculator's integer may be followed by '.0'."""
    s = re.sub(r"(?<=\d),\s?(?=\d{3}\b)", "", s or "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    x = float(m[-1])
    return int(x) if x.is_integer() else x

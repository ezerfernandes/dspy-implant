"""The calculator's "no more digits" write (the veto), solved against a frozen host and cached per host.

Ported from weight-space-micromachines `scripts/solve_veto.py` (commit ce65d7f): one residual direction v, added before
the final norm, that makes every digit token lose while keeping the host's own choice among the other tokens. It is fit
with Adam on the host's real hidden states at the ends of numbers in GSM8K training solutions (rows 2000-2299). No weight
of the host changes. On a CPU the fit takes tens of minutes (38 min for Qwen3-0.6B on the dev box), so the result is
cached on disk and keyed by the host. Unlike the script, the fit draws its batches from its own seeded generator, so it
never touches the global RNG. On Qwen3-0.6B the result matches the script's vector (cosine 1.0, rms 2.28437 vs
2.28437) and its report (held-out: no digit 99.89%, own non-digit choice kept 98.84%).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# openai/grade-school-math, pinned
GSM8K_TRAIN_URL = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
GSM8K_ROWS = (2000, 2300)
STEPS, LR, BATCH, MARGIN, KL_WEIGHT, SEED = 1500, 0.02, 256, 2.0, 0.5, 0


def gsm8k_texts(cache_dir: Path, rows: tuple[int, int] = GSM8K_ROWS) -> list[str]:
    r"""Return the solve_veto.py training texts for GSM8K train rows [rows).

    Each is 'Question: ...\nAnswer: ...', without the <<a*b=c>> annotations and the '#### answer' line. Downloads
    train.jsonl once into `cache_dir`.
    """
    path = Path(cache_dir) / "gsm8k_train.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with urllib.request.urlopen(GSM8K_TRAIN_URL, timeout=60) as r:
            tmp.write_bytes(r.read())
        tmp.replace(path)
    lines = path.read_text().splitlines()[rows[0] : rows[1]]
    out = []
    for line in lines:
        r = json.loads(line)
        body = re.sub(r"<<[^>]*>>", "", r["answer"].split("####")[0])
        out.append(f"Question: {r['question']}\nAnswer: {body}")
    return out


def solve_veto(model: Any, tok: Any, texts: Iterable[str], *, steps: int = STEPS, lr: float = LR, batch: int = BATCH, margin: float = MARGIN,
               kl_weight: float = KL_WEIGHT, seed: int = SEED) -> tuple[torch.Tensor, dict]:
    """Fit the veto direction on `texts` (solve_veto.py's algorithm). Returns (v of shape (d_model,), report).

    The report gives, on train and held-out number endings, how often no digit wins and how often the host's own
    non-digit choice is kept. Run it with no implants attached: it reads the residual stream before the final norm.
    """
    nnf = torch.nn.functional
    dev = model.lm_head.weight.device
    digits = [tok(str(d), add_special_tokens=False)["input_ids"][0] for d in range(10)]
    norm, head = model.model.norm, model.lm_head
    hidden, cap = [], {}
    hook = norm.register_forward_pre_hook(lambda _module, x: cap.__setitem__("h", x[0][0]))
    try:
        with torch.no_grad():
            for text in texts:
                ids = tok(text, return_tensors="pt").input_ids.to(dev)
                model.model(input_ids=ids)
                t = ids[0].tolist()
                # the last digit of a number; the true next token is not a digit
                hidden.extend(cap["h"][p].float() for p in range(len(t) - 1) if t[p] in digits and t[p + 1] not in digits)
    finally:
        hook.remove()
    if not hidden:
        msg = "no number endings in the texts"
        raise ValueError(msg)
    hidden = torch.stack(hidden)
    with torch.no_grad():
        base = head(norm(hidden.to(head.weight.dtype))).float()
        mask = torch.zeros(base.shape[1], dtype=torch.bool, device=dev)
        mask[digits] = True
        nondig_choice = base.masked_fill(mask, -1e9).argmax(-1)
        already = (~mask[base.argmax(-1)]).float().mean().item()
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(hidden), generator=g).to(dev)
    tr, va = perm[: int(0.8 * len(hidden))], perm[int(0.8 * len(hidden)) :]
    v = torch.zeros(hidden.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.Adam([v], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):  # hinge: no digit may win (by `margin`); otherwise stay close to the host's own distribution
            b = tr[torch.randint(len(tr), (batch,), generator=g).to(dev)]
            lg = head(norm((hidden[b] + v).to(head.weight.dtype))).float()
            lb = base[b]
            dmax = lg[:, digits].max(-1).values
            ndmax = lg.masked_fill(mask, -1e9).max(-1).values
            hinge = nnf.relu(dmax - ndmax + margin).mean()
            kl = nnf.kl_div(nnf.log_softmax(lg.masked_fill(mask, -1e9), -1), nnf.log_softmax(lb.masked_fill(mask, -1e9), -1), log_target=True, reduction="batchmean")
            loss = hinge + kl_weight * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
    v = v.detach()
    report = {"number_endings": len(hidden), "host_avoids_digit": already}
    with torch.no_grad():
        for name, idx in (("train", tr), ("held_out", va)):
            lg = torch.cat([head(norm((hidden[idx[i : i + 512]] + v).to(head.weight.dtype))).float() for i in range(0, len(idx), 512)]) if len(idx) else base[:0]
            report[name] = {"no_digit": (~mask[lg.argmax(-1)]).float().mean().item() if len(idx) else float("nan"),
                            "own_choice_kept": (lg.argmax(-1) == nondig_choice[idx]).float().mean().item() if len(idx) else float("nan")}
    report["v_rms"] = v.pow(2).mean().sqrt().item()
    return v.cpu(), report


def veto_path(cache_dir: Path, host_key: str) -> Path:
    """Return the cache file of the veto for `host_key`, keyed by the host, the GSM8K source and rows, and the fit settings."""
    settings = json.dumps([host_key, GSM8K_TRAIN_URL, GSM8K_ROWS, STEPS, LR, BATCH, MARGIN, KL_WEIGHT, SEED]).encode()
    key = hashlib.sha1(settings, usedforsecurity=False).hexdigest()[:20]
    return Path(cache_dir) / f"veto-{key}.pt"


def load_or_solve_veto(model: Any, tok: Any, *, host_key: str, cache_dir: Path | None, texts: Iterable[str] | None = None,
                       log: Callable[[str], object] = print) -> torch.Tensor:
    """Return the cached veto for this host, or solve it on GSM8K (or `texts`) and cache it.

    With cache_dir None there is no cache, and GSM8K then goes to a temporary folder. The file has solve_veto.py's
    format, {'v': tensor}, plus the fit report.
    """
    path = veto_path(cache_dir, host_key) if cache_dir is not None else None
    if path is not None and path.exists():
        return torch.load(path, map_location="cpu")["v"]
    log(f"solving the calculator's veto direction for {host_key} (a one-time fit; tens of minutes on a CPU)" + (f" -> {path}" if path else ""))
    if texts is None:
        if cache_dir is None:
            with tempfile.TemporaryDirectory() as tmpdir:
                texts = gsm8k_texts(Path(tmpdir))
        else:
            texts = gsm8k_texts(cache_dir)
    v, report = solve_veto(model, tok, texts)
    log(f"veto solved: {report}")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        torch.save({"v": v, "report": report, "host": host_key}, tmp)
        tmp.replace(path)
    return v

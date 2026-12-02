"""The call gate itself: a linear probe per machine on the host's hidden state, applied where a machine starts to write.

`CallGate` is the hook `ImplantSet` calls in its final-norm pre-hook (`ImplantSet(..., gate=)`, or
`ImplantBackend.set_gate`). For each machine it watches the positions where the machine's write is nonzero. A run of
such positions is one fire (one span). At a span's first position the gate reads the host's post-norm hidden state h
there (the host's own state, before any write is added) and scores it, s = w·h + b. If s < 0 the span is blocked: the
machine's writes are zeroed on that row until the machine falls silent, so the host writes those tokens itself. The
next span is a new decision. A machine with no probe always passes, and a pass where no machine writes is untouched,
so wherever the gate never blocks the host's logits are bit-identical to running without it.

This is the micromachines BBH call gate (`bbh_generic/callgate/`, a probe on the post-norm hidden state at the step the
host is about to emit '<tool_call>', latched once it blocks). Here the decision point is a machine's first write, and
the latch lasts for that span.

`fit_probe` fits (w, b) as the reference's `cg_train_probe.py` does: L2 logistic regression on standardized states,
split by item, with the threshold chosen on the training states so that a share `pass_true` of true fires passes, and
standardization and threshold folded into one (w, b).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

FORMAT = 1


@dataclass(frozen=True)
class Decision:
    """One gate decision: machine `machine` started a span on row `row` at completion offset `offset`.

    `score` is w·h + b (None when the machine has no probe and passes), `blocked` whether the span was blocked, and
    `state` the post-norm hidden state the score read (only while recording with states=True).
    """

    row: int
    offset: int
    machine: str
    score: float | None
    blocked: bool
    state: torch.Tensor | None = None


class CallGate:
    """Blocks a machine's span when its probe scores the host's state at the span's first position below 0.

    Args:
        probes: machine name -> (w, b), w of shape (d_model,). Machines without a probe always pass.
        host_key: the `ImplantBackend.host_key` of the host the probes read (their states are that host's); a backend
            running another host refuses the gate. None: not bound to a host.
        info: free-form metadata saved with the gate (e.g. the fit report).

    `counts` tallies, per machine, the spans decided and blocked since the gate was made (or `counts.clear()`).

    """

    def __init__(self, probes: Mapping[str, tuple[torch.Tensor, float]] | None = None, *, host_key: str | None = None,
                 info: Mapping[str, Any] | None = None) -> None:
        """Hold `probes` (on the CPU, in fp32), `host_key` and `info`; the gate has no file until `save` or `load`."""
        self.probes = {m: (torch.as_tensor(w).detach().float().cpu(), float(b)) for m, (w, b) in (probes or {}).items()}
        self.host_key = host_key
        self.info = dict(info or {})
        self.path: Path | None = None
        self.counts: dict[str, dict[str, int]] = {}
        self._firing: dict[str, torch.Tensor] = {}  # machine -> (B,) bool: it wrote at the previous position
        self._blocked: dict[str, torch.Tensor] = {}  # machine -> (B,) bool: its current span is blocked
        self._on_device: dict[tuple[str, torch.device], torch.Tensor] = {}
        self._log: list[Decision] | None = None
        self._keep_states = False

    def __repr__(self) -> str:
        """Name the gated machines and the file."""
        return f"CallGate(machines={sorted(self.probes)}, host_key={self.host_key!r}, path={self.path})"

    # --- recording ----------------------------------------------------------------------
    @contextlib.contextmanager
    def recording(self, *, states: bool = False) -> Iterator[list[Decision]]:
        """Collect the decisions taken inside the block (with the hidden states they read, if `states`)."""
        self._log, self._keep_states = [], states
        try:
            yield self._log
        finally:
            self._log, self._keep_states = None, False

    # --- the hook -----------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, h: torch.Tensor, writes: Mapping[str, torch.Tensor], *, norm: torch.nn.Module, prime: bool,
                 first_offset: int) -> dict[str, torch.Tensor]:
        """Return `writes` with blocked spans zeroed (ImplantSet's final-norm hook calls this).

        h is the residual stream entering the final norm, (B, T, d); writes maps each machine to its (B, T, d) writes;
        `norm` is the final norm (its forward gives the post-norm state); `prime` is True on a pass with no cached tokens,
        where every span starts over; position t of the pass decides completion offset `first_offset + t`.
        """
        out = {}
        for name, w in writes.items():
            nz = w.abs().sum(-1) > 0  # (B, T): the machine writes here
            firing, blocked = self._state(name, nz.shape[0], prime=prime, device=nz.device)
            keep = torch.ones_like(nz)
            last = -1
            for t in nz.any(0).nonzero()[:, 0].tolist():
                if t != last + 1:  # the positions in between were silent: every span ended
                    firing.zero_()
                    blocked.zero_()
                col = nz[:, t]
                rows = (col & ~firing).nonzero()[:, 0]
                if len(rows):
                    blocked[rows] = self._decide(name, h, rows, t, norm, first_offset)
                blocked &= col
                keep[:, t] = ~blocked
                firing.copy_(col)
                last = t
            if last != nz.shape[1] - 1:
                firing.zero_()
                blocked.zero_()
            out[name] = w if bool(keep.all()) else torch.where(keep[..., None], w, torch.zeros((), dtype=w.dtype, device=w.device))
        return out

    def _state(self, name: str, rows: int, *, prime: bool, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        firing = self._firing.get(name)
        if prime or firing is None or firing.shape[0] != rows or firing.device != device:
            self._firing[name] = torch.zeros(rows, dtype=torch.bool, device=device)
            self._blocked[name] = torch.zeros(rows, dtype=torch.bool, device=device)
        return self._firing[name], self._blocked[name]

    def _decide(self, name: str, h: torch.Tensor, rows: torch.Tensor, t: int, norm: torch.nn.Module, first_offset: int) -> torch.Tensor:
        probe = self.probes.get(name)
        state = None
        if probe is not None or self._keep_states:
            state = norm.forward(h[rows, t]).float()  # forward(), not __call__: the norm's hooks (the implants' write) stay out
        if probe is None:
            block = torch.zeros(len(rows), dtype=torch.bool, device=rows.device)
            scores: list[float | None] = [None] * len(rows)
        else:
            key = (name, state.device)
            if key not in self._on_device:
                self._on_device[key] = probe[0].to(state.device)
            s = state @ self._on_device[key] + probe[1]
            block = s < 0
            scores = s.tolist()
        tally = self.counts.setdefault(name, {"decided": 0, "blocked": 0})
        tally["decided"] += len(rows)
        tally["blocked"] += int(block.sum())
        if self._log is not None:
            kept = state.cpu() if self._keep_states and state is not None else None
            for i, (row, score, b) in enumerate(zip(rows.tolist(), scores, block.tolist(), strict=True)):
                self._log.append(Decision(row, first_offset + t, name, score, bool(b), None if kept is None else kept[i]))
        return block

    # --- files --------------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Save the gate to `path` (a torch file of tensors, numbers and strings) and remember it as the gate's file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": FORMAT, "probes": {m: {"w": w, "b": b} for m, (w, b) in self.probes.items()}, "host_key": self.host_key,
                    "info": self.info}, path)
        self.path = path.resolve()
        return self.path

    @classmethod
    def load(cls, path: str | Path) -> CallGate:
        """Load a gate saved with `save`; its file is `path`."""
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
        if data.get("format") != FORMAT:
            msg = f"{path} is not a call gate file (format {data.get('format')!r}, expected {FORMAT})"
            raise ValueError(msg)
        gate = cls({m: (p["w"], p["b"]) for m, p in data["probes"].items()}, host_key=data.get("host_key"), info=data.get("info"))
        gate.path = Path(path).resolve()
        return gate


# --- fitting ------------------------------------------------------------------------------
def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve of `scores` for binary `labels` (ties get average ranks); NaN without both classes."""
    labels = labels.bool()
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = torch.argsort(scores.double())
    s = scores.double()[order]
    ranks = torch.empty(len(s), dtype=torch.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def split_groups(groups: Sequence[Any], holdout: float, seed: int) -> torch.Tensor:
    """Return a (N,) bool mask of the training states: whole groups (items) go to train or test, a share `holdout` to test."""
    import random

    uniq = sorted(set(groups), key=str)
    random.Random(seed).shuffle(uniq)  # noqa: S311 - a seeded split
    test = set(uniq[: round(holdout * len(uniq))]) if len(uniq) > 1 else set()
    return torch.tensor([g not in test for g in groups], dtype=torch.bool)


def _rates(z: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    """At threshold 0 (veto iff z < 0): the share of true fires that pass and of false fires that are blocked."""
    pos, neg = y.bool(), ~y.bool()
    return {"true": int(pos.sum()), "false": int(neg.sum()),
            "true_passed": float((z[pos] >= 0).float().mean()) if pos.any() else float("nan"),
            "false_blocked": float((z[neg] < 0).float().mean()) if neg.any() else float("nan"), "auroc": auroc(z, y)}


def fit_probe(states: torch.Tensor, labels: torch.Tensor, *, groups: Sequence[Any] | None = None, holdout: float = 0.2,
              pass_true: float = 0.995, l2: float = 0.1, seed: int = 0) -> tuple[torch.Tensor, float, dict[str, Any]]:
    """Fit one probe: veto iff w·h + b < 0. Returns (w, b, report).

    `states` (N, d) are fire-start states and `labels` (N,) 1 for a true fire, 0 for a false one. States are split by
    `groups` (one group per item; default each state alone), a share `holdout` of groups to a test split. The probe is an
    L2 (`l2`; 0.1 is the reference's BBH probe v3) logistic regression on the training states, standardized. The
    threshold passes a share `pass_true` of the training true fires (the reference's rule): it lies halfway between the
    lowest true fire that must pass and the next lower training score, so float rounding in the folded probe cannot flip
    a training state. Standardization and threshold are folded into (w, b) in float64. The report gives the training and
    test pass rate of true fires, block rate of false fires and AUROC.
    """
    x = states.detach().float().cpu()
    y = torch.as_tensor(labels).float().cpu()
    groups = list(range(len(x))) if groups is None else list(groups)
    tr = split_groups(groups, holdout, seed)
    te = ~tr
    if not (y[tr] == 1).any() or not (y[tr] == 0).any():
        msg = f"the probe needs true and false fires among its training states (true {int((y[tr] == 1).sum())}, false {int((y[tr] == 0).sum())})"
        raise ValueError(msg)
    mu, sd = x[tr].mean(0), x[tr].std(0, unbiased=len(x[tr]) > 1) + 1e-6
    xn = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xn[tr] @ w + b, y[tr]) + l2 * (w * w).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        w64, mu64, sd64 = w.detach().double(), mu.double(), sd.double()
        z = ((x.double() - mu64) / sd64) @ w64 + float(b)
        zt = z[tr]
        cut = float(zt[y[tr] == 1].sort().values[max(0, math.floor((1 - pass_true) * int((y[tr] == 1).sum()) + 1e-9) - 1)])  # cg_train_probe.py
        below = zt[zt < cut]
        theta = (cut + float(below.max())) / 2 if len(below) else cut - 1.0
        w_folded = (w64 / sd64).float()
        b_folded = float(b) - theta - float((mu64 / sd64 * w64).sum())
        zf = x.double() @ (w64 / sd64) + b_folded  # = z - theta: veto iff < 0
    report = {"states": len(x), "dim": x.shape[1], "train": _rates(zf[tr], y[tr]), "test": _rates(zf[te], y[te]) if te.any() else None,
              "theta": theta, "pass_true": pass_true, "l2": l2, "holdout": holdout, "seed": seed}
    return w_folded, b_folded, report

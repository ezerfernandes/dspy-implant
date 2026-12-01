"""Dr.GRPO on the host with its implants attached (the micromachines `rl/` recipe, on ImplantBackend).

One update: draw `prompts_per_step` training examples, sample `group_size` completions for each with
`ImplantBackend.sample` (the implants drive inside generation and their writes are recorded), score every completion
by replaying it through the program and the user's metric, and take one optimizer step on the Dr.GRPO loss:

    loss = -sum_rows A_row * sum_tokens log p(token) / (rows * max_tokens),   A_row = r_row - mean(r_group)

with no standard-deviation scaling and no KL term, as in micromachines `train2.py`. A group whose rewards are all
equal has no signal and is skipped. Each batch of rollouts is used for one step (on-policy), so the PPO ratio is 1.

The log-probs come from a forward pass with the same implants attached as in the rollouts: a token an implant forced
then has probability ≈ 1 and ≈ 0 gradient, while tokens the host chose (including the end of a number under the
veto) train normally. Rows are right-padded only, so each machine reads a row from its first token.
Sampling uses the full distribution (top_k=0, top_p=1) at `temperature`, the distribution the loss differentiates.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.checkpoint import checkpoint

from dspy_implant.rl.host import LORA_TARGETS, MODES

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    import dspy

    from dspy_implant.rl.host import HostVersions

HEAD_CHUNK = 512  # completion positions per LM-head chunk in the loss (bounds the logits held at once)
SEED_STRIDE = 100_003  # more than the rollout batches of any one update: ImplantBackend.sample seeds batch k with seed + k


def rollout_seed(seed: int, step: int) -> int:
    """Return the sampling seed of update `step`; its batches use rollout_seed + k, never another update's seeds."""
    return (seed * 1_000_003 + step) * SEED_STRIDE


@dataclass(frozen=True)
class RLConfig:
    """The RL phase's settings: `rl_steps` and the `rl_kwargs` of ImplantOptimizer.

    Args:
        steps: optimizer updates per RL run.
        prompts_per_step: training examples per update.
        group_size: completions sampled per example (G).
        temperature: sampling temperature (the loss uses the same).
        max_tokens: new tokens per completion (default: the backend's max_tokens).
        lr: AdamW learning rate (default 1e-5 for LoRA, 1e-6 otherwise, the reference's full-fine-tune rate).
        mode: "lora" (default), "decoder" or "full" (see `dspy_implant.rl.host`).
        lora_rank, lora_alpha, lora_targets: the LoRA adapter (alpha defaults to 2 * rank).
        warmup: updates of linear learning-rate warm-up.
        grad_clip: gradient-norm clip.
        micro_batch: rows per loss forward pass (gradients accumulate over the update).
        rollout_batch: rows decoded together while sampling (default: the backend's batch_size).
        gradient_checkpointing: recompute activations in the backward pass (less memory).
        compare_alone: also train "RL alone" (implants detached) for the paired comparison.
        seed: data order, LoRA initialisation and sampling seeds; both arms share them.

    """

    steps: int
    prompts_per_step: int = 8
    group_size: int = 8
    temperature: float = 1.0
    max_tokens: int | None = None
    lr: float | None = None
    mode: str = "lora"
    lora_rank: int = 16
    lora_alpha: int | None = None
    lora_targets: tuple[str, ...] = LORA_TARGETS
    warmup: int = 0
    grad_clip: float = 1.0
    micro_batch: int = 8
    rollout_batch: int | None = None
    gradient_checkpointing: bool = True
    compare_alone: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        """Check the settings."""
        checks = {"steps": self.steps >= 1, "prompts_per_step": self.prompts_per_step >= 1, "group_size": self.group_size >= 2,  # noqa: PLR2004
                  "temperature": self.temperature > 0, "micro_batch": self.micro_batch >= 1, "lora_rank": self.lora_rank >= 1,
                  "warmup": self.warmup >= 0}
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            msg = f"invalid RL settings: {', '.join(f'{k}={getattr(self, k)!r}' for k in bad)}"
            raise ValueError(msg)
        if self.mode not in MODES:
            msg = f"unknown RL mode {self.mode!r}; expected one of {', '.join(MODES)}"
            raise ValueError(msg)

    @classmethod
    def from_kwargs(cls, steps: int, kwargs: Mapping[str, Any] | None = None) -> RLConfig:
        """Build the config from ImplantOptimizer's `rl_steps` and `rl_kwargs`; unknown keys are an error."""
        kwargs = dict(kwargs or {})
        known = {f.name for f in fields(cls)} - {"steps"}
        unknown = sorted(set(kwargs) - known)
        if unknown:
            msg = f"unknown rl_kwargs {unknown}; expected some of {sorted(known)} (the number of updates is rl_steps)"
            raise ValueError(msg)
        if "lora_targets" in kwargs:
            kwargs["lora_targets"] = tuple(kwargs["lora_targets"])
        return cls(steps=int(steps), **kwargs)

    @property
    def learning_rate(self) -> float:
        """`lr`, or the mode's default."""
        return self.lr if self.lr is not None else 1e-5 if self.mode == "lora" else 1e-6

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as recorded in the report."""
        d = asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        d["learning_rate"] = self.learning_rate
        return d


def group_advantages(rewards: Sequence[Sequence[float]]) -> list[list[float] | None]:
    """Dr.GRPO advantages per group: reward minus the group mean, no std scaling; None for a group with no spread."""
    out: list[list[float] | None] = []
    for group in rewards:
        mean = sum(group) / len(group)
        out.append(None if all(r == group[0] for r in group) else [r - mean for r in group])
    return out


def _chunk_logprobs(head: torch.nn.Module, hidden: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = head(hidden).float() / temperature
    return torch.log_softmax(logits, -1).gather(-1, targets[:, None])[:, 0]


def completion_logprobs(model: Any, rows: Sequence[tuple[Sequence[int], Sequence[int]]], *, temperature: float, pad_id: int) -> list[torch.Tensor]:
    """Log-probabilities (at `temperature`) of each row's completion tokens given its prompt, with gradients.

    `rows` are (prompt ids, completion ids) pairs; they are right-padded into one batch, so attached implants read each
    row from its first token. Only completion positions go through the LM head, in checkpointed chunks.
    """
    device = model.lm_head.weight.device
    seqs = [[*p, *c] for p, c in rows]
    width = max(map(len, seqs))
    ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=device)
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    rows_at, positions, targets = [], [], []
    for b, (p, c) in enumerate(rows):
        rows_at += [b] * len(c)
        positions += range(len(p) - 1, len(p) + len(c) - 1)  # position t predicts token t + 1
        targets += list(c)
    h = hidden[torch.tensor(rows_at, device=device), torch.tensor(positions, device=device)]
    tgt = torch.tensor(targets, device=device)
    lp = torch.cat([checkpoint(_chunk_logprobs, model.lm_head, h[i : i + HEAD_CHUNK], tgt[i : i + HEAD_CHUNK], temperature, use_reentrant=False)
                    for i in range(0, len(targets), HEAD_CHUNK)])
    return list(lp.split([len(c) for _, c in rows]))


def _order(n: int, per_step: int, rng: random.Random) -> Iterator[list[int]]:
    """Batches of example indices: passes over shuffled orders, so a batch repeats an example only when n < per_step."""
    pool: list[int] = []
    while True:
        batch: list[int] = []
        while len(batch) < per_step:
            if not pool:
                pool = list(range(n))
                rng.shuffle(pool)
            batch.append(pool.pop())
        yield batch


def _training_mode(model: Any, *, on: bool, checkpointing: bool) -> None:
    if on:
        model.train()
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        if checkpointing and getattr(model, "is_gradient_checkpointing", False):
            model.gradient_checkpointing_disable()
        model.eval()
        if model.lm_head.weight.is_cuda:  # rollouts and the loss alternate shapes: hand the training buffers back (8 GiB cards)
            torch.cuda.empty_cache()


class _Trainer:
    """One host version's training state: the backend, the replay, the optimizer and the prompt cache."""

    def __init__(self, backend: Any, replay: Any, examples: Sequence[dspy.Example], config: RLConfig, params: list[torch.nn.Parameter]) -> None:
        self.backend, self.replay, self.examples, self.config, self.params = backend, replay, examples, config, params
        self.opt = torch.optim.AdamW(params, lr=config.learning_rate, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        tok = backend.tokenizer
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.max_tokens = config.max_tokens or backend.max_tokens
        self._prompts: dict[int, tuple[str, list[int]]] = {}

    def prompt(self, i: int) -> tuple[str, list[int]]:
        """Return example `i`'s prompt and its token ids (rendered once)."""
        if i not in self._prompts:
            text = self.replay.prompt(self.examples[i])
            self._prompts[i] = (text, self.backend.tokenizer(text, add_special_tokens=False)["input_ids"])
        return self._prompts[i]

    def rollouts(self, step: int, idx: list[int]) -> tuple[list[list[Any]], list[list[float]]]:
        """Sample `group_size` completions for each example in `idx` and score them."""
        c = self.config
        groups = self.backend.sample([self.prompt(i)[0] for i in idx], n=c.group_size, temperature=c.temperature, top_p=1.0, top_k=0,
                                     max_tokens=self.max_tokens, seed=rollout_seed(c.seed, step), batch_rows=c.rollout_batch)
        rewards = [[self.replay.score(self.examples[i], call.completion) for call in group] for i, group in zip(idx, groups, strict=True)]
        return groups, rewards

    def update(self, rows: list[tuple[list[int], tuple[int, ...]]], weights: list[float], n_sampled: int, lr: float) -> tuple[float, float]:
        """Take one optimizer step on the Dr.GRPO loss over `rows`; return the loss and the gradient norm before clipping."""
        c, model = self.config, self.backend.model
        for g in self.opt.param_groups:
            g["lr"] = lr
        _training_mode(model, on=True, checkpointing=c.gradient_checkpointing)
        norm, total = n_sampled * self.max_tokens, 0.0  # Dr.GRPO divides by a constant: every sampled row counts
        try:
            for k in range(0, len(rows), c.micro_batch):
                lps = completion_logprobs(model, rows[k : k + c.micro_batch], temperature=c.temperature, pad_id=self.pad_id)
                loss = -sum(w * lp.sum() for w, lp in zip(weights[k : k + c.micro_batch], lps, strict=True)) / norm
                loss.backward()
                total += float(loss.detach())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, c.grad_clip))
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        finally:
            _training_mode(model, on=False, checkpointing=c.gradient_checkpointing)
        return total, grad_norm


def _record(step: int, groups: list[list[Any]], rewards: list[list[float]], advantages: list[list[float] | None], rows: int,
            **extra: float) -> dict[str, Any]:
    calls = [c for g in groups for c in g]
    n = len(calls)
    return {"step": step, "reward": sum(map(sum, rewards)) / n, "groups_without_spread": sum(a is None for a in advantages) / len(advantages),
            "rows_trained": rows, "completion_tokens": sum(len(c.token_ids) for c in calls) / n,
            "truncated": sum(c.finish_reason == "length" for c in calls) / n, "fired_share": sum(c.fired for c in calls) / n,
            "writes_per_completion": sum(len(c.writes) for c in calls) / n, **extra}


def train_version(*, backend: Any, replay: Any, examples: Sequence[dspy.Example], implants: Sequence[str], config: RLConfig,
                  host: HostVersions, name: str, log_path: Path | None = None) -> dict[str, Any]:
    """Train host version `name` with `implants` attached, for `config.steps` updates on `examples`.

    `replay` gives each example's prompt (`replay.prompt(example)`) and scores a completion
    (`replay.score(example, completion)`): `dspy_implant.rl.program.ProgramReplay`. Each update's record is appended to
    `log_path` (JSON lines) and returned in the summary.
    """
    if not examples:
        msg = "RL needs training examples"
        raise ValueError(msg)
    backend.set_implants(list(implants))
    torch.manual_seed(config.seed)  # the same LoRA initialisation for every arm
    trainer = _Trainer(backend, replay, examples, config, host.add(name))
    batches = _order(len(examples), config.prompts_per_step, random.Random(config.seed))  # noqa: S311 - a seeded data order
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    try:
        for step in range(1, config.steps + 1):
            idx = next(batches)
            t0 = time.perf_counter()
            groups, rewards = trainer.rollouts(step, idx)
            t1 = time.perf_counter()
            advantages = group_advantages(rewards)
            rows = [(trainer.prompt(i)[1], call.token_ids, a) for i, group, adv in zip(idx, groups, advantages, strict=True)
                    for call, a in zip(group, adv or (), strict=False) if a and call.token_ids]
            lr = config.learning_rate * (min(1.0, step / config.warmup) if config.warmup else 1.0)
            loss, grad_norm = (trainer.update([(p, c) for p, c, _ in rows], [a for _, _, a in rows], len(idx) * config.group_size, lr)
                               if rows else (0.0, 0.0))
            record = _record(step, groups, rewards, advantages, len(rows), loss=loss, grad_norm=grad_norm, lr=lr, rollout_s=t1 - t0,
                             train_s=time.perf_counter() - t1)
            history.append(record)
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
    finally:
        host.freeze(name)
    return {"version": name, "implants": list(implants), "steps": len(history), "seconds": time.perf_counter() - t_start,
            "reward_first": history[0]["reward"] if history else None, "reward_last": history[-1]["reward"] if history else None,
            "history": history}

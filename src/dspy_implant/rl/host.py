"""The host RL trains: versions of it, switchable in place, and loading a saved one on top of the base model.

`HostVersions` holds the base host and one trained version per RL arm on one ImplantBackend's model:

* `mode="lora"` (default): one `peft` LoRA adapter per version on the attention and MLP projections. The base host is
  the model with its adapters disabled. The final norm, the LM head and the (tied) embeddings never change, so the
  implants' readers and their write directions stay valid (`implants.host_fingerprint`).
* `mode="decoder"`: the decoder layers' own weights are trained; embeddings, final norm and LM head stay frozen, so
  the fingerprint is unchanged too.
* `mode="full"`: every weight, as in the micromachines reference. Training moves the norm and the LM head a little.

Every mode changes the residual stream the calculator's end-of-number veto reads, so a trained host keeps the veto it
was trained with, and `veto_quality` measures how well that veto still works on it. For "decoder" and "full", every
version (and the base) is a CPU copy of the trained tensors, swapped into the model when a version is used.

A saved host is a folder holding a LoRA adapter (`adapter_config.json`) or the trained tensors
(`host_weights.safetensors`, keyed by parameter name), plus `host.json` (the base host's cache key, under which the
write directions and the veto it was trained and evaluated with are cached) and `veto.pt` (that veto, when one was in
use). `ImplantBackend(host_adapter=folder)` applies it with `apply_host_adapter` right after loading the base model,
before any implant is built, and runs it with those write directions and that veto, whatever the mode: the program it
rebuilds is the one the final check evaluated.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

HOST_WEIGHTS = "host_weights.safetensors"
HOST_INFO = "host.json"  # {"base_cache_key": ..., "mode": ...}
HOST_VETO = "veto.pt"  # the veto the host was trained with ({"v": tensor}, micromachines' solve_veto.py format)
HOST_FILES = ("adapter_config.json", "adapter_model.safetensors", HOST_WEIGHTS, HOST_INFO, HOST_VETO)  # identify a trained host
MODES = ("lora", "decoder", "full")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# The implants read the (tied) embeddings and write through the final norm and the LM head: LoRA must leave them alone.
FROZEN_FOR_IMPLANTS = ("lm_head", "embed_tokens", "norm")


def adapter_digest(path: str | Path) -> str:
    """Return a short sha256 of a trained host's files (its adapter or tensors), for `ImplantBackend.host_key`."""
    import hashlib

    path = Path(path)
    h = hashlib.sha256()
    for name in HOST_FILES:
        if (path / name).exists():
            h.update(name.encode())
            h.update((path / name).read_bytes())
    return h.hexdigest()[:16]


def trained_host_info(path: str | Path) -> dict[str, Any]:
    """Return what a trained host's folder records: `base_cache_key` and `mode` (from host.json), and `veto` (a path or None)."""
    import json

    path = Path(path)
    info = json.loads((path / HOST_INFO).read_text()) if (path / HOST_INFO).exists() else {}
    info["veto"] = str(path / HOST_VETO) if (path / HOST_VETO).exists() else None
    return info


@torch.no_grad()
def apply_host_adapter(model: Any, path: str | Path) -> Any:
    """Apply the trained host in `path` to `model` and return the model to use (the same base model, with merged weights)."""
    path = Path(path)
    if (path / "adapter_config.json").exists():
        from peft import PeftModel

        return PeftModel.from_pretrained(model, str(path)).merge_and_unload()
    if (path / HOST_WEIGHTS).exists():
        from safetensors.torch import load_file

        for name, tensor in load_file(path / HOST_WEIGHTS).items():
            param = model.get_parameter(name)
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        return model
    msg = f"{path} holds no trained host: expected a peft adapter (adapter_config.json) or {HOST_WEIGHTS}"
    raise ValueError(msg)


class HostVersions:
    """The base host (`None`) and named trained versions of `backend`'s model; see the module docstring."""

    def __init__(self, backend: Any, *, mode: str = "lora", lora_rank: int = 16, lora_alpha: int | None = None,
                 lora_targets: Iterable[str] = LORA_TARGETS) -> None:
        """Manage versions of `backend.model`, trained in `mode` (LoRA rank, alpha and target modules for "lora")."""
        if mode not in MODES:
            msg = f"unknown host training mode {mode!r}; expected one of {', '.join(MODES)}"
            raise ValueError(msg)
        if mode == "lora" and getattr(backend, "host_adapter", None) is not None:
            msg = (f"RL with LoRA starts from the base model: this backend already runs a trained host (host_adapter="
                   f"{backend.host_adapter}), and a new adapter saved on top of it would reload without it. Load the base "
                   "model, or use mode='decoder' or 'full' (they save whole tensors)")
            raise ValueError(msg)
        bad = [t for t in lora_targets if any(f in t for f in FROZEN_FOR_IMPLANTS)]
        if mode == "lora" and bad:
            msg = (f"LoRA targets {bad} would change what the implants read or write through (embeddings, final norm, LM head); "
                   "train the attention and MLP projections only")
            raise ValueError(msg)
        self.backend = backend
        self.mode = mode
        self.lora = {"r": int(lora_rank), "lora_alpha": int(lora_alpha or 2 * lora_rank), "target_modules": list(lora_targets)}
        self.active: str | None = None
        self.versions: list[str] = []
        self._lock = threading.Lock()
        self._peft: Any = None  # the PeftModel wrapping backend.model ("lora")
        self._base: dict[str, torch.Tensor] | None = None  # CPU copies of the trained tensors ("decoder", "full")
        self._saved: dict[str, dict[str, torch.Tensor]] = {}
        self._base_cache_key = backend.cache_key  # before any training moves the fingerprint

    @property
    def model(self) -> Any:
        """The Hugging Face model the versions live on (the backend's, with any LoRA layers injected in place)."""
        return self.backend.model

    def _tensor_names(self) -> list[str]:
        names = [n for n, _ in self.model.named_parameters()]
        return names if self.mode == "full" else [n for n in names if n.startswith("model.layers.")]

    # --- versions ---------------------------------------------------------------------
    def add(self, name: str) -> list[torch.nn.Parameter]:
        """Start version `name` equal to the base host, make it active and return its trainable parameters."""
        if name in self.versions:
            msg = f"host version {name!r} exists already"
            raise ValueError(msg)
        if self.mode == "lora":
            from peft import LoraConfig, get_peft_model

            config = LoraConfig(lora_dropout=0.0, **self.lora)
            if self._peft is None:
                self._peft = get_peft_model(self.model, config, adapter_name=name)
            else:
                self._peft.add_adapter(name, config)
        elif self._base is None:
            self._base = {n: self.model.get_parameter(n).detach().to("cpu", copy=True) for n in self._tensor_names()}
        self.versions.append(name)
        self.use(name, force=True)
        params = self._params(name)
        for p in params:
            p.requires_grad_(requires_grad=True)
        return params

    def _params(self, name: str) -> list[torch.nn.Parameter]:
        if self.mode == "lora":
            return [p for n, p in self._peft.named_parameters() if f".{name}." in n and "lora_" in n]
        return [self.model.get_parameter(n) for n in self._tensor_names()]

    @torch.no_grad()
    def freeze(self, name: str) -> None:
        """End training of version `name`: freeze its parameters (and keep a CPU copy of a "decoder"/"full" version)."""
        for p in self._params(name):
            p.requires_grad_(requires_grad=False)
        if self.mode != "lora":
            self._saved[name] = {n: self.model.get_parameter(n).detach().to("cpu", copy=True) for n in self._tensor_names()}

    @torch.no_grad()
    def use(self, name: str | None, *, force: bool = False) -> None:
        """Make version `name` (None: the base host) the one the model runs. Cheap when it is already active."""
        with self._lock:
            if name == self.active and not force:
                return
            if name is not None and name not in self.versions:
                msg = f"no host version {name!r}; have {self.versions}"
                raise ValueError(msg)
            if self.mode == "lora":
                if self._peft is not None:
                    if name is None:
                        self._peft.base_model.disable_adapter_layers()
                    else:
                        self._peft.base_model.enable_adapter_layers()
                        self._peft.base_model.set_adapter(name)
                        for n, p in self._peft.named_parameters():  # set_adapter makes the adapter trainable: undo it
                            if "lora_" in n:
                                p.requires_grad_(requires_grad=False)
            elif self._base is not None:
                source = self._base if name is None else self._saved.get(name, self._base)  # a fresh version starts at base
                for n, t in source.items():
                    self.model.get_parameter(n).copy_(t)
            self.active = name

    # --- saving -----------------------------------------------------------------------
    def save(self, name: str, path: str | Path) -> Path:
        """Save version `name` as a host folder `ImplantBackend(host_adapter=...)` loads, under `path`; return the folder."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.mode == "lora":
            self._peft.save_pretrained(str(path), selected_adapters=[name])
            return path / name if (path / name / "adapter_config.json").exists() else path
        from safetensors.torch import save_file

        tensors = self._saved.get(name)
        if tensors is None:
            msg = f"host version {name!r} is still training: freeze it before saving"
            raise ValueError(msg)
        save_file({n: t.contiguous() for n, t in tensors.items()}, path / HOST_WEIGHTS)
        return path

    def keep(self, name: str | None, path: str | Path | None = None) -> str | None:
        """Make version `name` (None: the base) the backend's host for good and drop the others.

        A kept version is saved under `path` first, with `host.json` (the base host's cache key) and the veto it was
        trained with (`veto.pt`), and recorded as the backend's `host_adapter`, so a saved program rebuilds the host
        and runs it with the same write directions and veto. The backend's `host_key` then names the trained host.
        Returns the host folder (None for the base host).
        """
        import json

        folder = None
        if name is not None:
            if path is None:
                msg = "keeping a trained host needs a folder to save it in"
                raise ValueError(msg)
            folder = Path(self.save(name, path))
            (folder / HOST_INFO).write_text(json.dumps({"base_cache_key": self._base_cache_key, "mode": self.mode}))
            veto = getattr(self.backend, "_veto", None)
            if veto is not None:
                torch.save({"v": veto.detach().cpu(), "source": self._base_cache_key}, folder / HOST_VETO)
            folder = str(folder)
        self.use(name)
        if self.mode == "lora" and self._peft is not None:
            self.backend.model = self._peft.merge_and_unload() if name is not None else self._peft.unload()
            self._peft = None
        for p in self.model.parameters():
            p.requires_grad_(requires_grad=False)
        self._base, self._saved = None, {}
        self.versions, self.active = [], None  # the kept host is the backend's host now: the new base
        b = self.backend
        b.host_adapter = folder
        b._init_kwargs["host_adapter"] = folder  # noqa: SLF001 - the arguments a saved program rebuilds the backend from
        b._host_key = None  # noqa: SLF001 - recomputed for the kept host (its adapter digest) on next use
        b._cache_key = self._base_cache_key  # noqa: SLF001 - machines built from now on use the write directions it was trained with
        return folder


@torch.no_grad()
def veto_quality(model: Any, tok: Any, veto: torch.Tensor, texts: Iterable[str]) -> dict[str, float]:
    """Measure how well `veto` ends numbers on `model`, at each number ending in `texts` (a digit whose next token is not one).

    `no_digit` is the share where adding the veto makes a non-digit win; `own_choice_kept` the share where it is the
    host's own best non-digit token (`veto.solve_veto`'s report, for a given veto on a given host). RL changes the
    residual stream the veto reads, so a trained host should be checked with the veto it keeps. Run with no implants
    attached.
    """
    digits = [tok(str(d), add_special_tokens=False)["input_ids"][0] for d in range(10)]
    norm, head = model.model.norm, model.lm_head
    cap: dict[str, torch.Tensor] = {}
    hook = norm.register_forward_pre_hook(lambda _module, x: cap.__setitem__("h", x[0][0]))
    hidden = []
    try:
        for text in texts:
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(head.weight.device)
            model.model(input_ids=ids)
            t = ids[0].tolist()
            hidden.extend(cap["h"][p].float() for p in range(len(t) - 1) if t[p] in digits and t[p + 1] not in digits)
    finally:
        hook.remove()
    if not hidden:
        return {"number_endings": 0, "no_digit": float("nan"), "own_choice_kept": float("nan")}
    h = torch.stack(hidden)
    mask = torch.zeros(head.weight.shape[0], dtype=torch.bool, device=h.device)
    mask[digits] = True
    base = head(norm(h.to(head.weight.dtype))).float()
    own = base.masked_fill(mask, -1e9).argmax(-1)
    with_veto = head(norm((h + veto.to(h)).to(head.weight.dtype))).float().argmax(-1)
    return {"number_endings": len(h), "no_digit": (~mask[with_veto]).float().mean().item(),
            "own_choice_kept": (with_veto == own).float().mean().item()}

"""S3: one RL train step on CPU with calc_s4 attached: LoRA, full fine-tune, or full fine-tune of the decoder layers only.

A fixed batch in TRL's layout (left-padded DSPy prompts + right-padded completions in the trained format), a Dr.GRPO
loss with advantages +1/-1 (on-policy, so ratio 1), TRL's fused LM head and gradient checkpointing, AdamW. Reports the
step's time and memory, and what it does to the implants' assumptions:

* `host_fingerprint` (final norm + LM head) keys the cached write directions: if it moves, a reloaded backend re-solves
  them (about 10 minutes per machine on this CPU);
* the reader: calc_s4's symbol flags over the whole (tied) embedding matrix, before and after;
* the head check: each write's argmax margin through the host's norm and LM head, as implants.check_head.

    PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s3_lora_vs_full.py --mode lora|full|decoder
"""

import common as C  # noqa: I001 - sets MKL_CBWR and threads before torch

import argparse
import gc
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["lora", "full", "decoder"])
ap.add_argument("--lr", type=float, default=None, help="default: 2e-5 for LoRA, 1e-6 (the micromachines recipe) otherwise")
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--rank", type=int, default=16)
args = ap.parse_args()
lr = args.lr or (2e-5 if args.mode == "lora" else 1e-6)
C.start_watchdog()

from micromachines import SPECS, first, symbol_token_ids  # noqa: E402
from trl.trainer.utils import add_fused_lm_head  # noqa: E402

from dspy_implant.arithmetic import make_splits  # noqa: E402
from dspy_implant.implants import host_fingerprint  # noqa: E402

backend = C.load_backend()
program, adapter = C.make_program()
tok, model = backend.tokenizer, backend.model
net = backend._machines[C.MACHINE]
res = {"mode": args.mode, "lr": lr, "rows": args.rows}
gc.collect()
res["rss_after_load_gb"] = C.rss_gb()


@torch.no_grad()
def reader_flags():
    E = model.get_input_embeddings().weight
    return torch.cat([net.symbols(E[i:i + 8192]) for i in range(0, E.shape[0], 8192)]).to(torch.bool)


@torch.no_grad()
def head_margins():
    """implants.check_head's margins for the digit and sign writes (OS and OE carry the veto setup, not a token)."""
    ids = symbol_token_ids(tok, C.MACHINE)
    outs = SPECS[C.MACHINE]["out"]
    g = torch.Generator(device="cpu").manual_seed(0)
    h = torch.randn(64, 1, model.config.hidden_size, generator=g) * 10
    margins = {}
    for i, sym in enumerate(outs):
        if sym in ("OS", "OE"):
            continue
        tid = first(ids[sym])
        lg = model.lm_head(model.model.norm(h + net.out_dirs[i] * net.gain)).float()[:, 0]
        own = lg[:, tid].clone()
        lg[:, tid] = float("-inf")
        margins[sym] = (own - lg.max(-1).values).min().item()
    return margins


fp0, flags0, margins0 = host_fingerprint(model), reader_flags(), head_margins()

# the fixed batch ------------------------------------------------------------------------------------
train, _ = make_splits(args.rows, 0, seed=1, ops=("*",))
prompts = [tok(C.render_prompt(backend, program, adapter, ex.question), add_special_tokens=False)["input_ids"] for ex in train]
comps = [tok(f"[[ ## plan ## ]]\nWe compute {ex.a} * {ex.b} = {ex.answer}\n\n[[ ## answer ## ]]\n{ex.answer}\n\n[[ ## completed ## ]]<|im_end|>",
             add_special_tokens=False)["input_ids"] for ex in train]
pad = tok.pad_token_id
P, Cm = max(map(len, prompts)), max(map(len, comps))
ids = torch.tensor([[pad] * (P - len(p)) + p + c + [pad] * (Cm - len(c)) for p, c in zip(prompts, comps, strict=True)])
mask = torch.tensor([[0] * (P - len(p)) + [1] * (len(p) + len(c)) + [0] * (Cm - len(c)) for p, c in zip(prompts, comps, strict=True)])
labels = ids.masked_fill(mask == 0, -100)
labels[:, :P] = -100
adv = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(args.rows)])[:, None]
res["tokens"] = {"prompt_padded": P, "completion_padded": Cm, "rows": args.rows}

# trainable parameters -------------------------------------------------------------------------------
add_fused_lm_head(model)
model.config.use_cache = False
if args.mode == "lora":
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trained = get_peft_model(model, lora)
else:
    trained = model
    for name, p in model.named_parameters():
        p.requires_grad_(args.mode == "full" or name.startswith("model.layers."))
trained.train()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
params = [p for p in trained.parameters() if p.requires_grad]
res["trainable_params"] = sum(p.numel() for p in params)
opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
hook = C.MaskAwareImplants(backend)

t0 = time.perf_counter()
lp = trained(input_ids=ids, attention_mask=mask, labels=labels, fused_lm_head=True).log_probs[:, -Cm:]
cmask = mask[:, -Cm:].float()
loss = -(torch.exp(lp - lp.detach()) * adv * cmask).sum() / (args.rows * Cm)  # Dr.GRPO, ratio 1
t1 = time.perf_counter()
loss.backward()
t2 = time.perf_counter()
opt.step()
opt.zero_grad(set_to_none=False)  # keep the grads allocated, as during training
t3 = time.perf_counter()
hook.remove()
res.update(forward_s=t1 - t0, backward_s=t2 - t1, optimizer_s=t3 - t2, rss_after_step_gb=C.rss_gb(), peak_rss_gb=C.peak_rss_gb())

if args.mode == "lora":
    trained = trained.merge_and_unload()  # the deployable host: LoRA folded into q/k/v/o/gate/up/down
flags1 = reader_flags()
res["fingerprint_unchanged"] = host_fingerprint(model) == fp0
res["reader_tokens_with_changed_flags"] = int((flags0 != flags1).any(-1).sum())
margins1 = head_margins()
res["head_margin_min_before"] = min(margins0.values())
res["head_margin_min_after"] = min(margins1.values())
res["head_margin_max_abs_change"] = max(abs(margins1[k] - margins0[k]) for k in margins0)
print(res, flush=True)
C.save(f"s3_{args.mode}", res)

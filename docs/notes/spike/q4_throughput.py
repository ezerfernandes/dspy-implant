"""Q4: CPU throughput of greedy decoding with the calculator hooked, at batch sizes 1, 8 and 32 (and without it).

Each batch is B copies of the real ChainOfThought chat prompt (no padding needed), decoded for a fixed number of new
tokens with no early stop. Prefill and decode are timed separately; tokens/s counts generated tokens over decode time.
Attached.prime and Attached.step already return pending as (B, T, d) and (B, 1, d), so batching needs no reshaping.

uv run python docs/notes/spike/q4_throughput.py [--batches 1,8,32] [--new 64]
"""

import argparse
import json
import time

import common
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--batches", default="1,8,32")
ap.add_argument("--new", type=int, default=64)
ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch default)")
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)

model, tok = common.load(args.model)
prompt = common.chat_prompt(tok, "What is 582 × 193?") + "[[ ## reasoning ## ]]\n"
p = tok(prompt, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def run(B, net):
    ids = torch.tensor([p] * B)
    t0 = time.perf_counter()
    if net is not None:
        net.prime(ids)
    o = model.model(input_ids=ids, use_cache=True)
    past = o.past_key_values
    t1 = time.perf_counter()
    for _ in range(args.new):
        nxt = model.lm_head(o.last_hidden_state[:, -1]).float().argmax(-1)
        if net is not None:
            net.step(nxt)
        o = model.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
        past = o.past_key_values
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1


net, secs = common.attach(model, tok, machines=("calc_s3",), model_id=args.model)
rows = []
print(f"torch threads {torch.get_num_threads()}, prompt {len(p)} tokens, {args.new} new tokens per row, attach {secs:.0f}s")
for B in [int(x) for x in args.batches.split(",")]:
    for label in ("plain", "calc_s3"):
        if label == "plain":
            net.detach()
        else:
            net.hook = model.model.norm.register_forward_pre_hook(net._add)
        run(B, net if label != "plain" else None)  # warm-up
        pre, dec = run(B, net if label != "plain" else None)
        row = dict(batch=B, implant=label, prompt_tokens=len(p), new_tokens=args.new, prefill_s=round(pre, 2), decode_s=round(dec, 2),
                   tok_per_s=round(B * args.new / dec, 1), threads=torch.get_num_threads())
        rows.append(row)
        print(row, flush=True)
net.detach()
(common.OUT / "q4.json").write_text(json.dumps(rows, indent=1))

"""Q4b (bead .4): throughput of ImplantBackend's batched decoding against one call at a time.

16 real ChainOfThought chat prompts ('What is A × B?'), greedy, max_tokens 64, calc_s3 attached. 'sequential' runs
them one after another with batch_size=1. 'batched B' submits them from B threads with batch_size=B, so the backend
decodes B rows together. Tokens/s counts generated tokens over wall time, prefill included. Also checks that every
configuration produces the same completions and implant writes.

uv run python docs/notes/spike/q4b_batched.py [--n 16] [--max_tokens 64] [--batches 4,8,16]
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import common  # noqa: F401  (sets MKL_CBWR before torch loads)

from dspy_implant import ImplantBackend

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--max_tokens", type=int, default=64)
ap.add_argument("--batches", default="4,8,16")
args = ap.parse_args()

backend = ImplantBackend(args.model, device="cpu", dtype="float32", temperature=0.0, max_tokens=args.max_tokens, implants=("calc_s3",))
rng = random.Random(0)
prompts = [common.chat_prompt(backend.tokenizer, f"What is {rng.randint(100, 999)} × {rng.randint(100, 999)}?") for _ in range(args.n)]


def key(c):
    return c.completion, c.output_tokens, c.writes


def run(batch: int):
    backend.batch_size = backend.concurrency = batch
    t0 = time.perf_counter()
    if batch == 1:
        calls = [backend.generate(p) for p in prompts]
    else:
        with ThreadPoolExecutor(max_workers=batch) as ex:
            calls = list(ex.map(backend.generate, prompts))
    dt = time.perf_counter() - t0
    toks = sum(c.output_tokens for c in calls)
    return calls, dict(batch=batch, seconds=round(dt, 1), tokens=toks, tok_per_s=round(toks / dt, 1), fired=sum(c.fired for c in calls))


ref, row = run(1)
rows = [dict(row, label="sequential")]
print(rows[-1], flush=True)
for b in (int(x) for x in args.batches.split(",")):
    calls, row = run(b)
    row.update(label=f"batched {b}", identical=[key(c) for c in calls] == [key(c) for c in ref], speedup=round(rows[0]["seconds"] / row["seconds"], 2))
    rows.append(row)
    print(rows[-1], flush=True)
(common.OUT / "q4b.json").write_text(json.dumps(rows, indent=1))

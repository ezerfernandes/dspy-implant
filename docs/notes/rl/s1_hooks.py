"""S1: does the implant hook stay correct on TRL's generate and loss paths? (No training.)

(c) The prompt we render for the program's predictor is the one the program sends through ImplantBackend.
(a) TRL's generate path: left-padded `model.generate` called directly (not ImplantBackend.generate_batch), with the
    mask-aware hook and without it (the raw ImplantSet reads the left padding). Compared with generate_batch, which
    reads each row from its first real token: same tokens, same implant writes?
(b) TRL's loss path: `add_fused_lm_head(model)` then `model(input_ids, attention_mask, labels, fused_lm_head=True)`,
    on TRL's layout (left-padded prompt + right-padded completion), as GRPOTrainer._get_per_token_logps_and_entropies
    calls it. Log-probs of the completion tokens with the implants on (mask-aware / raw) and off, and per row unpadded.

    PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s1_hooks.py
"""

import common as C  # noqa: I001 - sets MKL_CBWR and threads before torch

import time

import torch

C.start_watchdog()
N_ROWS, MAX_NEW = 4, 64

from dspy_implant.arithmetic import make_splits  # noqa: E402

backend = C.load_backend(max_tokens=MAX_NEW)
program, adapter = C.make_program()
tok, model = backend.tokenizer, backend.model
train, _ = make_splits(N_ROWS, 0, seed=0, ops=("*", "/", "+", "-"))
res = {"rows": N_ROWS, "max_new": MAX_NEW, "questions": [ex.question for ex in train]}

# (c) rendered prompt == the prompt the program actually sends ---------------------------------------
import dspy  # noqa: E402

prompts = [C.render_prompt(backend, program, adapter, ex.question) for ex in train]
with backend.record_calls() as calls, dspy.context(lm=backend.lm(), adapter=adapter):
    try:
        program(question=train[0].question)
    except Exception as e:  # noqa: BLE001 - only the recorded prompt matters
        print("program call raised", type(e).__name__)
res["c_prompt_matches_program"] = bool(calls) and calls[0].prompt == prompts[0]
trl_ids = [tok(text=p)["input_ids"] for p in prompts]  # GRPOTrainer._tokenize_prompts for plain-text prompts
own_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
res["c_trl_tokenization_matches"] = trl_ids == own_ids
res["prompt_tokens"] = [len(x) for x in own_ids]
print("(c)", res["c_prompt_matches_program"], res["c_trl_tokenization_matches"], res["prompt_tokens"], flush=True)

# (a) generate paths --------------------------------------------------------------------------------
t0 = time.perf_counter()
ref = backend.generate_batch(prompts, max_tokens=MAX_NEW)
res["a_ref_seconds"] = time.perf_counter() - t0
ref_writes = [[(w.offset, w.token_id) for w in c.writes] for c in ref]

pad = tok.pad_token_id
L = max(len(x) for x in own_ids)
input_ids = torch.tensor([[pad] * (L - len(x)) + x for x in own_ids])
attn = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in own_ids])
eos = list(backend._eos)
gen_kw = dict(input_ids=input_ids, attention_mask=attn, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None,
              top_k=None, pad_token_id=pad, eos_token_id=eos)


def completions(out):
    rows = []
    for b in range(out.shape[0]):
        new = out[b, L:].tolist()
        end = next((i + 1 for i, t in enumerate(new) if t in eos), len(new))
        rows.append(new[:end])
    return rows


for mode in ("mask_aware", "raw"):
    hook = C.MaskAwareImplants(backend, mask_aware=(mode == "mask_aware"))
    with torch.no_grad():
        out, fires, secs = hook.generate(model, **gen_kw)
    hook.remove()
    rows = completions(out)
    texts = [tok.decode(r, skip_special_tokens=True) for r in rows]
    writes = [[(s, rows[b][s]) for (bb, s) in fires if bb == b and s < len(rows[b])] for b in range(N_ROWS)]
    res[f"a_{mode}"] = {"seconds": secs, "tokens": sum(map(len, rows)),
                        "same_text_as_generate_batch": [t == r.completion for t, r in zip(texts, ref, strict=True)],
                        "same_writes_as_generate_batch": [w == rw for w, rw in zip(writes, ref_writes, strict=True)],
                        "writes_per_row": [len(w) for w in writes]}
    if mode == "mask_aware":
        comp_ids, comp_writes = rows, writes
    print("(a)", mode, res[f"a_{mode}"], flush=True)
res["a_ref_writes_per_row"] = [len(w) for w in ref_writes]
res["a_ref_completions"] = [c.completion for c in ref]

# (b) TRL's loss path -------------------------------------------------------------------------------
from trl.trainer.utils import add_fused_lm_head  # noqa: E402

add_fused_lm_head(model)
Cmax = max(len(c) for c in comp_ids)
ids_b = torch.cat([input_ids, torch.tensor([c + [pad] * (Cmax - len(c)) for c in comp_ids])], 1)
mask_b = torch.cat([attn, torch.tensor([[1] * len(c) + [0] * (Cmax - len(c)) for c in comp_ids])], 1)
fired_pos = [{o for o, _ in w} for w in comp_writes]  # the mask-aware rollout's own writes


def logps(ids, mask, keep):
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :-keep] = -100
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask, labels=labels, fused_lm_head=True).log_probs[:, -keep:]


variants = {}
for mode in ("mask_aware", "raw"):
    hook = C.MaskAwareImplants(backend, mask_aware=(mode == "mask_aware"))
    t0 = time.perf_counter()
    variants[mode] = logps(ids_b, mask_b, Cmax)
    res[f"b_forward_seconds_{mode}"] = time.perf_counter() - t0
    hook.remove()
iset = backend._implants
iset.detach()
variants["off"] = logps(ids_b, mask_b, Cmax)
backend.set_implants([C.MACHINE])  # re-attach (the built machine is cached)

unpadded = []
hook = C.MaskAwareImplants(backend)
for b in range(N_ROWS):
    one = torch.tensor([own_ids[b] + comp_ids[b]])
    unpadded.append(logps(one, torch.ones_like(one), len(comp_ids[b]))[0])
hook.remove()


def at(lp, b, positions):
    return [float(lp[b, s]) for s in sorted(positions)]


summary = []
for b in range(N_ROWS):
    n = len(comp_ids[b])
    on, raw, off = variants["mask_aware"][b, :n], variants["raw"][b, :n], variants["off"][b, :n]
    fp = sorted(fired_pos[b])
    other = [s for s in range(n) if s not in fired_pos[b]]
    summary.append({
        "completion_tokens": n, "fired_positions": len(fp),
        "logp_fired_on_min": min((float(on[s]) for s in fp), default=None),
        "logp_fired_off_mean": (sum(float(off[s]) for s in fp) / len(fp)) if fp else None,
        "logp_fired_off_min": min((float(off[s]) for s in fp), default=None),
        "max_abs_diff_unfired_on_vs_off": max((abs(float(on[s] - off[s])) for s in other), default=0.0),
        "max_abs_diff_on_vs_raw": float((on - raw).abs().max()),
        "max_abs_diff_padded_vs_unpadded": float((on - unpadded[b]).abs().max()),
        "fired_on_vs_unpadded": at(variants["mask_aware"], b, fp) == [float(unpadded[b][s]) for s in fp],
        # per write: OE carries the end-of-number veto direction (it nudges the host, it does not force a token);
        # digits, '-', '.' and OS (the space after '=') force their token.
        "writes": [{"offset": w.offset, "symbol": w.symbol, "token": w.token, "logp_on": float(on[w.offset]), "logp_off": float(off[w.offset])}
                   for w in ref[b].writes if w.offset < n],
    })
forced = [w for row in summary for w in row["writes"] if w["symbol"] != "OE"]
veto = [w for row in summary for w in row["writes"] if w["symbol"] == "OE"]
res["b_forced_writes"] = {"n": len(forced), "logp_on_min": min((w["logp_on"] for w in forced), default=None),
                          "logp_off_mean": sum(w["logp_off"] for w in forced) / max(1, len(forced)),
                          "logp_off_min": min((w["logp_off"] for w in forced), default=None)}
res["b_veto_writes"] = {"n": len(veto), "logp_on": [w["logp_on"] for w in veto], "logp_off": [w["logp_off"] for w in veto]}
print("(b) forced", res["b_forced_writes"], "veto", res["b_veto_writes"], flush=True)
res["b_rows"] = summary
res["b_layout"] = {"prompt_len_padded": L, "completion_len_padded": Cmax}
res["peak_rss_gb"] = C.peak_rss_gb()
for row in summary:
    print("(b)", row, flush=True)
C.save("s1_hooks", res)

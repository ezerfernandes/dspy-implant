"""S2: a tiny TRL GRPOTrainer run on CPU with calc_s4 attached, LoRA on the host.

The rollouts are TRL's own (`model.generate` on left-padded prompts) and the loss is TRL's own (fused LM head); the
implants ride along through ImplantBackend's hooks plus common.MaskAwareImplants. Prompts are what the compiled
program's predictor sends (ChainOfThought + ChatAdapter, the scripted instruction, Qwen3 chat template, thinking off);
the reward is the arithmetic metric on the ChatAdapter-parsed completion.

Before and after training: a greedy eval with the implants attached (accuracy, fired share, calculator exactness).

    PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s2_trl_tiny.py [--steps 3] [--prompts 2] [--G 4]
"""

import common as C  # noqa: I001 - sets MKL_CBWR and threads before torch

import argparse
import shutil
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--prompts", type=int, default=2, help="prompts per update")
ap.add_argument("--G", type=int, default=4, help="completions per prompt")
ap.add_argument("--max-new", type=int, default=96)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--n-eval", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
C.start_watchdog()

import dspy  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from dspy_implant.arithmetic import make_splits  # noqa: E402
from dspy_implant.implants import host_fingerprint  # noqa: E402

t_load = time.perf_counter()
backend = C.load_backend(max_tokens=args.max_new)
program, adapter = C.make_program()
train, val = make_splits(args.steps * args.prompts, args.n_eval, seed=args.seed)
res = {"args": vars(args), "load_seconds": time.perf_counter() - t_load, "rss_after_load_gb": C.rss_gb()}
fp0 = host_fingerprint(backend.model)

print("eval before", flush=True)
before = C.greedy_eval(backend, program, adapter, val, max_tokens=args.max_new)
res["eval_before"] = before
print({k: v for k, v in before.items() if k != "items"}, flush=True)

ds = Dataset.from_list([{"prompt": C.render_prompt(backend, program, adapter, ex.question), "question": ex.question, "answer": ex.answer}
                        for ex in train])
hook = C.MaskAwareImplants(backend, count_generate=True)
timeline: list[dict] = []
rollouts: list[dict] = []


def reward(prompts, completions, question, answer, **kwargs):
    """The arithmetic metric on each parsed completion; also logs the implant's fires for this generation batch."""
    timeline.append({"event": "reward", "t": time.perf_counter()})
    fires, hook.fires = hook.fires, []
    per_row = [sum(1 for r, _ in fires if r == i) for i in range(len(completions))]
    scores = [C.score(backend, program, adapter, dspy.Example(question=q, answer=a).with_inputs("question"), c)
              for q, a, c in zip(question, answer, completions, strict=True)]
    for q, c, s, n in zip(question, completions, scores, per_row, strict=True):
        rollouts.append({"question": q, "completion": c, "score": s, "writes": n})
    return scores


class Clock(TrainerCallback):
    def on_step_begin(self, a, state, control, **kw):
        timeline.append({"event": "step_begin", "t": time.perf_counter(), "step": state.global_step})

    def on_step_end(self, a, state, control, **kw):
        timeline.append({"event": "step_end", "t": time.perf_counter(), "step": state.global_step, "rss_gb": C.rss_gb()})

    def on_log(self, a, state, control, logs=None, **kw):
        timeline.append({"event": "log", "step": state.global_step, "logs": dict(logs or {})})


out_dir = C.OUT / "s2_trainer"
cfg = GRPOConfig(
    output_dir=str(out_dir), max_steps=args.steps, per_device_train_batch_size=args.prompts * args.G,
    num_generations=args.G, gradient_accumulation_steps=1, max_completion_length=args.max_new, temperature=1.0,
    loss_type="dr_grpo", scale_rewards="none", beta=0.0, learning_rate=args.lr, lr_scheduler_type="constant",
    warmup_steps=0, logging_steps=1, save_strategy="no", report_to="none", use_cpu=True, bf16=False,
    gradient_checkpointing=True, seed=args.seed, disable_tqdm=True, dataloader_num_workers=0,
)
lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
trainer = GRPOTrainer(model=backend.model, reward_funcs=[reward], args=cfg, train_dataset=ds,
                      processing_class=backend.tokenizer, peft_config=lora, callbacks=[Clock()])
n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
res["trainable_params"] = n_train
res["implants_still_hooked"] = backend.implants
print("trainable params", n_train, "rss", round(C.rss_gb(), 2), flush=True)

t0 = time.perf_counter()
trainer.train()
res["train_seconds"] = time.perf_counter() - t0
res["generate_passes"] = hook.generate_passes
hook.remove()

steps, cur = [], {}
for ev in timeline:
    if ev["event"] == "step_begin":
        cur = {"step": ev["step"] + 1, "t0": ev["t"]}
    elif ev["event"] == "reward" and "t0" in cur:
        cur["generate_s"] = ev["t"] - cur["t0"]
        cur["t1"] = ev["t"]
    elif ev["event"] == "step_end" and "t1" in cur:
        cur.update(train_s=ev["t"] - cur["t1"], total_s=ev["t"] - cur["t0"], rss_gb=ev["rss_gb"])
        steps.append({k: v for k, v in cur.items() if k not in ("t0", "t1")})
logs = [ev["logs"] for ev in timeline if ev["event"] == "log"]
for s, lg in zip(steps, [lg for lg in logs if "reward" in lg], strict=False):
    s.update({k: lg.get(k) for k in ("reward", "reward_std", "loss", "grad_norm", "completions/mean_length",
                                      "completions/clipped_ratio", "entropy", "frac_reward_zero_std")})
res["steps"] = steps
res["trl_logs"] = logs
res["rollouts"] = rollouts
res["rollout_fired_share"] = sum(r["writes"] > 0 for r in rollouts) / max(1, len(rollouts))
res["rollout_reward_mean"] = sum(r["score"] for r in rollouts) / max(1, len(rollouts))
for s in steps:
    print("step", s, flush=True)

print("eval after", flush=True)
backend.model.eval()
after = C.greedy_eval(backend, program, adapter, val, max_tokens=args.max_new)
res["eval_after"] = after
print({k: v for k, v in after.items() if k != "items"}, flush=True)
res["fingerprint_unchanged_with_lora"] = host_fingerprint(backend.model) == fp0
res["lora_delta_norm"] = float(sum(p.detach().float().norm() ** 2 for n, p in trainer.model.named_parameters() if "lora_B" in n) ** 0.5)
res["peak_rss_gb"] = C.peak_rss_gb()
res["torch_threads"] = torch.get_num_threads()
C.save("s2_trl_tiny", res)
shutil.rmtree(out_dir, ignore_errors=True)

"""RL on the host with its implants attached (v0.3, `ImplantOptimizer(freeze_host=False)`).

An in-house Dr.GRPO loop on ImplantBackend's own batched generation, with LoRA through `peft` by default (the `rl`
extra). `docs/notes/rl-grpo-spike.md` explains the choices. Nothing here is imported by `import dspy_implant`.
"""

# THACO RSI Engine (`v33`–`v34`)

Open-ended **Recursive Self-Improvement (RSI)** & neuro-symbolic evolution engine for **THACO**, featuring an **Immutable Trusted Computing Base (`TCBKernel`)**, **Lucid Dreaming Sandbox**, **Decree-Level Scaling (`1..5`)**, and **Merkle-Ruflo (`v3.80.10`) Evidence Gating**.

## Components
- `thaco_rsi_evolver.py`: Two-plane RSI engine (`TCBKernel` + `MutableCognitiveLayer`), `GoalNegotiator` (`--ask-only`, `--interactive`, `--decree-level 1..5`), `ResidualSynthesizer`, `StitchCompressor`, `MAPElitesArchive`, and `WakeSleepEngine` with Lucid Dreaming (`_is_lucid_dream`).
- `thaco_v33_bridge.py`: Per-grid `PerceptionLattice`, `TypedGridDSL`, hardened `ASTAllowlistSandbox` (`unshare -Un` + `rlimit`), GBNF-constrained local LLM proposer, pluggable `--frontier-endpoint`, and `MerkleRufloLedger`.
- `non_ai_factor_local.py`: Optional local `1B` GGUF contrarian critic (`llama-cpp-python`).
- `THACO_DEVELOPMENT.md`: Baseline (`v24.5`–`v27.0`) and AGI evolution roadmap (`v28.0`–`v36.0`).
- `AGENT_SYSTEM.md`: 2-bot (`Neon` + `Carbon`) + `Non-AI Factor` observer architecture notes.

## Quickstart
```bash
pip install numpy
# Optional for local 1B GGUF proposer / Non-AI Factor:
# pip install llama-cpp-python huggingface_hub

# Ask clarifying questions for an open-ended goal
python3 thaco_rsi_evolver.py --ask-only --goal "be AGI"

# Run interactive goal-directed RSI with Lucid Dreaming at decree level 4
python3 thaco_rsi_evolver.py --interactive --goal "be AGI" --decree-level 4

# Run sandbox security self-test on v33 bridge
python3 thaco_v33_bridge.py --test-sandbox
```

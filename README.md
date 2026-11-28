# THACO RSI Engine (`v33`–`v35`)

Open-ended **Recursive Self-Improvement (RSI)** & neuro-symbolic evolution engine for **THACO**, featuring an **Immutable Trusted Computing Base (`TCBKernel`)**, **Batched Forked TCB Sandbox**, **Lucid Dreaming & Diagnostic Counterexamples**, **Decree-Level Scaling (`1..5`)**, and **Merkle-Ruflo (`v3.80.10`) Evidence Gating**.

## Components
- `thaco_rsi_evolver.py` (`v35`):
  - **Immutable TCB (`TCBKernel`)**: Self-pinning SHA-256 tamper check, zero test leakage (`TaskView`), memoized AST allowlist + `unshare -Un` + `os.fork()` per-child `RLIMIT_AS`/`SIGALRM` batched sandbox (`run_hardened_sandbox_multi`), and 6-probe External Anchor Suite.
  - **Tier-0 (`Tier0Reflex`) & Tier-1 (`ResidualCritic` + `ResidualSynthesizer`)**: Uses `best_preds` structured error masks and contrastive predicates for targeted AST repair (`~6.8x–9.4x` faster across all 30 ARC-AGI-2 tasks).
  - **Epistemic Goal Negotiation (`GoalNegotiator`)**: `--ask-only`, `--interactive`, `--decree-level 1..5`, `--midrun-answers-json`, and `--auto-renegotiate` with hash-chained `goal_renegotiations` logging.
  - **Wake-Sleep & Lucid Dreaming (`WakeSleepEngine` + `StitchCompressor` + `MAPElitesArchive`)**: Counterfactual + diagnostic counterexample dreams (`diag_circuit_decoy`, `diag_sym_noise`).
- `thaco_v33_bridge.py`: Per-grid `PerceptionLattice`, `TypedGridDSL`, `ASTAllowlistSandbox`, GBNF-constrained local LLM proposer, pluggable `--frontier-endpoint`, and `MerkleRufloLedger`.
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

# Run fast v35 RSI with Lucid Dreaming & auto-renegotiation at decree level 4
python3 thaco_rsi_evolver.py --goal "be AGI" --decree-level 4 --auto-renegotiate

# Run interactive goal-directed RSI
python3 thaco_rsi_evolver.py --interactive --goal "be AGI" --decree-level 5

# Run sandbox security self-test on v33 bridge
python3 thaco_v33_bridge.py --test-sandbox
```

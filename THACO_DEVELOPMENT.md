# THACO Development Memory & AGI Blueprint (`v28.0` – `v32.0`)

Saved for future THACO development work. Also stored as the persistent skill `thaco-development`.

## Current Baseline (`v24.5` – `v27.0` + `ruflo@3.80.10`)
- **World Modeling & Formal Safety (`v27.0-A`, `v25.2`)**: Hybrid `PRISM-WM` MoE + `SharedBrain` grid world model + Interval-MDP **PRISM probabilistic shield** (`100%` verified navigation on stochastic 7×7 and 9×9 grids; `.prism` MDP export).
- **Verified Imagination / Self-Training (`v26.0`)**: Ensemble imagination + independent simulator verifier (`1,144/1,200` accepted; `100%` clean / `97.92%` noisy on unseen 11×11 grids).
- **Closed-Loop Cognitive Cycle (`v26.0`)**: NL goal parsing → world-model planning → simulator verification → Ruflo gating (`19/20 = 95%`).
- **Bounded Language & Sensory (`v26.0`, `v27.0-C`)**: `100%` compositional 2-step arithmetic + OOD abstention; `[B, 128, 16]` spatial-spectral MaleCNS GNN + SSL on 64 audio episodes (`~30–35%` unbiased, `biological_benefit_gate: false`).
- **ARC-AGI-2 Object-Graph Baseline (`v27.0-B`)**: Object-relational GNN + reflective DSL harness (`0/30` solved, `blocked`).
- **Evidence-Gated (`ruflo@3.80.10`)**: Hashed, independently verified, logged to Ruflo memory (`checkpoint_promotion: false`).

## Blueprint Summary (`v28.0` → `v32.0`)
- **`v28.0`**: Open TCB (Merkle-DAG + SQLite Vault, WIT/JSON capability schemas), MaleCNS quarantine, untrusted LLM/VLM Spec Compiler + Two-Layer Goal Validation.
- **`v29.0`**: Compositional Fluid Reasoning (Object-Centric DSL, Stitch/DreamCoder wake-sleep, execution-residual diff repair, ARC-AGI-2 `>= 25%`).
- **`v30.0`**: Grounded Open-World Safety (Hierarchical JEPA/RSSM, VQ/Predicate CEGAR Option-MDPs, ACI `[P_min, P_max]`, PRISM-VoI curiosity).
- **`v31.0`**: Safe Continual Self-Improvement (Two-Speed Plasticity, Shadow-to-Canary `checkpoint_promotion`, Anchor + Fuzz Critic + Lower-95% CI gate, ARC-AGI-2 `>= 50%`).
- **`v32.0`**: Autonomous Epistemic AGI Swarm (Two-Plane `ruflo` swarm: Plane A sandboxed agents / Plane B deterministic cryptographic gate).

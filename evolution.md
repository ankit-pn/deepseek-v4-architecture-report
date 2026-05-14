# Architecture Evolution: V2 → V4

## Overview

```
V2 (2024):    MLA + DeepSeekMoE          ← KV cache compression, fine-grained MoE
V3 (2024):    + MTP + Aux-loss-free       ← Multi-token prediction, stable routing
R1 (2025):    + GRPO + DSA               ← RL without critic, sparse attention
V3.2 (2025):  + RLVR + post-training      ← Verifiable reward, specialist training
V4 (2026):    CSA/HCA + mHC + Muon       ← 1M context, 10× KV reduction
```

## DeepSeek-V2 (2024)

**Key innovations:**
- **MLA (Multi-head Latent Attention):** Compress KV cache into a low-dimensional latent vector. Instead of storing full K,V matrices, store a compressed latent and reconstruct on-the-fly. KV cache reduced by ~75-85%.
- **DeepSeekMoE:** First introduction of fine-grained expert segmentation + shared expert isolation.

## DeepSeek-V3 (Late 2024)

**Key innovations:**
- **MTP (Multi-Token Prediction):** Predict D future tokens at each position using auxiliary heads. Improves training efficiency and long-range pattern learning. Dropped at inference — no overhead.
- **Auxiliary-loss-free load balancing:** Dynamic bias adjustment for expert routing instead of gradient-conflicting auxiliary loss.
- **Scale:** 671B total, 37B activated, 61 layers, 256 routed experts.

## DeepSeek-R1 (Early 2025)

**Key innovations:**
- **GRPO (Group Relative Policy Optimization):** RL training without a critic model. Uses group scores as baseline instead of a learned value function. ~2× cheaper RL training.
- **DSA (DeepSeek Sparse Attention):** Lightweight indexer network that scores all KV positions and picks top-k. Foundation for V4's CSA.
- **Reasoning:** Chain-of-thought trained via RL.

## DeepSeek-V3.2 (Mid 2025)

**Key innovations:**
- **RLVR (Reinforcement Learning from Verifiable Rewards):** Hybrid of verifier-based rewards (math/code) + LLM-as-judge rewards (writing/instruction).
- **Post-training pipeline:** Multi-stage SFT + domain-specific specialists.
- Same architecture as V3, better training.

## DeepSeek-V4 (April 2026)

**Key innovations:**

| Innovation | Problem Solved | Impact |
|---|---|---|
| CSA (Compressed Sparse Attention) | O(n²) attention at 1M context | 4× compression + top-k sparse = O(n) |
| HCA (Heavily Compressed Attention) | Global context coverage at low cost | 128× compression, dense over few entries |
| Hybrid interleaved CSA/HCA | Combine precise retrieval + broad coverage | Best of both worlds |
| mHC (Manifold-Constrained Hyper-Connections) | Signal degradation in deep stacks | Stable 61-layer training |
| Muon optimizer | AdamW suboptimal for matrix params | Faster convergence, stable training |
| Fused MoE kernel (MegaMoE) | Communication bottleneck in expert parallelism | 1.5-1.96× speedup |
| FP4 QAT | Model weight memory | ~50% reduction vs FP8 |
| On-disk KV cache | Cross-session prefix reuse | ~0.3s load vs seconds of prefill |
| Anticipatory routing | Training instability from MoE routing | Prevents loss spikes at scale |
| On-policy distillation | Multi-domain specialist consolidation | Unified model from domain experts |

## Comparison Summary

| Metric | V2 | V3 | V3.2 | V4-Flash | V4-Pro |
|---|---|---|---|---|---|
| Total params | 236B | 671B | 671B | 284B | 1.6T |
| Activated params | 21B | 37B | 37B | 13B | 49B |
| Layers | ~54 | 61 | 61 | 43 | 61 |
| Hidden dim | 4096 | 7168 | 7168 | 4096 | 7168 |
| Routed experts | 64 | 256 | 256 | 256 | 384 |
| Activated/token | 6 | 8 | 8 | 6 | 6 |
| Attention | MLA | MLA | MLA | CSA/HCA | CSA/HCA |
| Context length | 128K | 128K | 128K | 1M | 1M |
| KV cache at 1M | — | — | ~47.5 GB | ~3.5 GB | ~5.0 GB |
| Pre-training tokens | 8T | 14.8T | 14.8T | 32T | 33T |

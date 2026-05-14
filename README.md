# DeepSeek V4 Architecture — Deep Dive

A comprehensive breakdown of DeepSeek V4's architecture, covering attention mechanisms, MoE design, KV cache management, and how autoregressive transformers work under the hood.

## Table of Contents

1. [Autoregressive Transformer Basics](./autoregressive-transformer.md)
   - Prefill vs Decode
   - The KV Cache
   - Causal Masking
2. [Attention Mechanism](./attention.md)
   - Q, K, V projections explained
   - Multi-Head Attention
   - Why Q is needed (and why only K,V are cached)
3. [Mixture of Experts (MoE)](./moe.md)
   - What is an "expert"?
   - Shared vs Routed experts
   - Fine-grained expert segmentation
   - Comparison across V2 → V3 → V4
4. [DeepSeek V4 Core Innovations](./v4-architecture.md)
   - CSA (Compressed Sparse Attention)
   - HCA (Heavily Compressed Attention)
   - Hybrid interleaved attention layout
   - mHC (Manifold-Constrained Hyper-Connections)
   - Muon Optimizer
5. [KV Cache Management](./kv-cache.md)
   - KV cache sizing at 1M tokens
   - FP8 storage and mixed precision
   - Three-tier cache hierarchy (HBM → RAM → NVMe)
   - On-disk prefix caching
6. [Serving & Inference Performance](./serving.md)
   - FLOPs per token comparison
   - TPS on H100
   - Prefix caching and session management
   - Scaling to 10M context window
7. [Architecture Evolution](./evolution.md)
   - V2: MLA + DeepSeekMoE
   - V3: MTP + Aux-loss-free routing
   - R1: GRPO + DSA
   - V3.2: RLVR + post-training
   - V4: CSA/HCA + mHC + Muon

## Quick Reference

| Model | Total Params | Activated Params | Layers | Hidden Dim | Routed Experts | Activated Experts | KV Cache at 1M |
|---|---|---|---|---|---|---|---|
| V3/V3.2 | 671B | 37B | 61 | 7168 | 256 | 8 | ~47.5 GB |
| V4-Flash | 284B | 13B | 43 | 4096 | 256 | 6 | ~3.5 GB |
| V4-Pro | 1.6T | 49B | 61 | 7168 | 384 | 6 | ~5.0 GB |

## Repo Contents

- `README.md` — This index
- `autoregressive-transformer.md` — How tokens are generated step by step
- `attention.md` — The Q/K/V algebra, multi-head attention, causal masking
- `moe.md` — DeepSeekMoE architecture, shared vs routed experts
- `v4-architecture.md` — CSA, HCA, mHC, Muon explained
- `kv-cache.md` — KV cache sizing, FP8, three-tier storage, on-disk caching
- `serving.md` — FLOPs, TPS, prefix caching, scaling analysis
- `evolution.md` — Full architecture evolution from V2 through V4

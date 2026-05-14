# Serving & Inference Performance

## FLOPs per Token at 1M Context

From Figure 1 of the DeepSeek V4 paper (chart values read via vision):

| Model | Single-token FLOPs | vs V3.2 |
|---|---|---|
| V3.2 (baseline) | ~1.1 TFLOPs | — |
| V4-Pro | ~0.3 TFLOPs | **3.7× lower (27%)** |
| V4-Flash | ~0.11 TFLOPs | **9.8× lower (10%)** |

Standard attention at 1M would be O(n²) ≈ infeasible. V4's CSA makes it O(n) by fixing top-k at 512/1024.

## Decode Throughput (TPS) on H100 SXM (FP8)

Memory bandwidth bound, not compute bound:

| Model | Activated params | Weight size (FP8) | HBM bandwidth | TPS (batch=1) |
|---|---|---|---|---|
| V4-Flash | 13B | 13 GB | 3.35 TB/s | **~200-250** |
| V4-Pro | 49B | 49 GB | 3.35 TB/s | **~55-65** |

For comparison:
- V3.2 at 4K context: ~70 TPS (MLA attention + 37B activated)
- V3.2 at 1M context: Much worse (attention becomes bottleneck)
- V4 at 1M context: Same as at 4K (attention cost is constant)

## Serving Density at 1M Context

| Model | KV cache/user | Users fitting 80 GB HBM (KV only) |
|---|---|---|
| V3.2 | ~47.5 GB | ~1 |
| V4-Pro | ~5.0 GB | ~16 |
| V4-Flash | ~3.5 GB | ~22 |

On a GB200 NVL72 (72 × 192 GB HBM3e = ~13.8 TB total):
- V4-Pro weights (1.6T at FP8): ~1.6 TB
- V4-Pro KV for 100 concurrent 1M users: 100 × 5 GB = 500 GB (3.6% of total HBM)

## KV Cache Loading Times

| Cache tier | Bandwidth | V4-Flash (3.5 GB) | V4-Pro (5.0 GB) | V3.2 (47.5 GB) |
|---|---|---|---|---|
| GPU HBM | 3.35 TB/s | Instant | Instant | Instant |
| CPU RAM | 50 GB/s | ~0.07s | ~0.1s | ~0.95s |
| NVMe Gen4 | 5 GB/s | ~0.7s | ~1.0s | ~9.5s |
| NVMe Gen5 | 10 GB/s | ~0.35s | ~0.5s | ~4.75s |

## Scaling to 10M Context

### What scales linearly (10×)

- KV cache size: 3.5-5 GB → 35-50 GB (still fits single GPU!)
- HCA attention cost: 7.8K → 78K entries per query (MQA, still O(n))
- Indexer scoring: 250K → 2.5M entries to score (O(n))
- Prefill FLOPs: roughly 10× more

### What stays constant

- CSA top-k attention: 512/1024 entries (fixed, doesn't grow)
- SWA window: 128 tokens (fixed)
- Per-token decode cost beyond attention: same (MoE is independent of context)

### What needs architectural changes

| Component | Current (1M) | Needed for 10M |
|---|---|---|
| CSA m | 4 | 8 or 16 |
| HCA m' | 128 | 256 or 512 |
| Indexer | Single-level | Hierarchical (coarse → fine) |
| top-k | 1024 | 2048-4096 |
| RoPE | Partial (64 dims) | YaRN-scaled |
| Training tokens | 32T-33T | + 10M phase |

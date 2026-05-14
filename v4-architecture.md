# DeepSeek V4 Core Innovations

## CSA: Compressed Sparse Attention

CSA combines two ideas: **KV compression** + **sparse selection**.

### Step 1: KV Compression

Every `m=4` consecutive tokens are merged into 1 compressed entry using a learned weighted average with overlapping windows:

```
Raw tokens:  [t₀, t₁, t₂, t₃, t₄, t₅, t₆, t₇, ...]
                │    │    │    │
                └────┴────┴────┘
                       ↓  learned weighted average
                 C₀ (overlaps with C₁)
                           │    │    │    │
                           └────┴────┴────┘
                                  ↓
                            C₁ (overlaps with C₂)
```

Result: sequence length reduced by **4×** from 1M → 250K entries.

### Step 2: Lightning Indexer (Sparse Selection)

A lightweight indexer scores all 250K compressed entries and selects the **top-k** (512 for Flash, 1024 for Pro):

```python
# Indexer queries (low-rank, small dimension)
indexer_q = compress(x) @ W_indexer_up  # [1, c_I]

# Score each compressed block
scores = [indexer_q @ K_compressed_i for i in range(250K)]

# Pick top-k
selected = argsort(scores)[-k:]  # only 512 or 1024
```

### Step 3: Core Attention

Only the selected compressed entries participate in attention:

```python
# MQA (Multi-Query Attention) — shared K,V, multiple Q heads
output = attention(Q=x, K=K_selected, V=V_selected)  # [1, d_k]
```

Plus a **sliding window** of 128 recent tokens for local fine-grained context.

## HCA: Heavily Compressed Attention

Even more aggressive: every `m' = 128` tokens → 1 entry. No sparse selection — **dense attention over heavily compressed entries**.

```
At 1M tokens:  1M / 128 ≈ 7,800 entries
Each query attends to ALL 7,800 entries (cheap MQA)
```

## Hybrid Interleaved Layout

CSA and HCA layers alternate throughout the stack:

```
V4-Flash (43 layers):
  Layer  0-1:   SWA only (warm up)
  Layer  2:     CSA (precise retrieval, top-k=512)
  Layer  3:     HCA (broad coverage, m'=128)
  Layer  4:     CSA
  Layer  5:     HCA
  ...alternating...
```

Each type compensates for the other's blind spots.

## mHC: Manifold-Constrained Hyper-Connections

**Problem:** Standard residual connections (`y = x + F(x)`) can cause signal degradation in deep stacks.

**Innovation:** Replace simple addition with a mixing matrix constrained to be **doubly stochastic** (Birkhoff polytope):

```python
# Standard residual:
y = x + FFN(x)

# mHC:
z = reshape(x)                    # expand dims
A = dynamic_generate_A(x)         # input-dependent pre-mix
B = doubly_stochastic_generate(x) # mapping matrix (spectral norm = 1)
C = dynamic_generate_C(x)         # input-dependent post-mix
y = A*x + B*FFN(C*x)             # stable mixing
```

**Why it works:** The Birkhoff constraint ensures the mapping matrix's spectral norm is bounded by 1, making the transformation **non-expansive** — stable signal propagation through 61 layers.

## Muon Optimizer

**Problem:** AdamW normalizes each parameter's gradient independently, which is suboptimal for matrix-shaped parameters (most of a transformer).

**Solution:** Replace AdamW with Muon for all matrix weights:

```python
# AdamW:   W -= lr · m / sqrt(v + ε)     (per-element)
# Muon:    W -= lr · orthogonalize(M)     (matrix-level)

def muon_update(W, grad, momentum):
    M = momentum * M_prev + grad          # Nesterov momentum
    # Hybrid Newton-Schulz orthogonalization
    M = M / ||M||_F                       # normalize
    for _ in range(8):                    # Stage 1: aggressive
        M = 3.44*M - 4.78*(M@M.T)@M + 2.03*(M@M.T)²@M
    for _ in range(2):                    # Stage 2: precise
        M = 2*M - 1.5*(M@M.T)@M + 0.5*(M@M.T)²@M
    W -= lr * M * sqrt(max(n,m)) * γ      # rescale
```

Embeddings, prediction head, and RMSNorm weights still use AdamW.

## Architecture Config Summary

| Config | V4-Flash | V4-Pro |
|---|---|---|
| Layers | 43 | 61 |
| Hidden dim | 4096 | 7168 |
| CSA m | 4 | 4 |
| HCA m' | 128 | 128 |
| CSA top-k | 512 | 1024 |
| MQA heads | 64 | 128 |
| Head dim | 512 | 512 |
| Q compression dim | 1024 | 1536 |
| SWA window | 128 | 128 |
| Routed experts | 256 | 384 |
| Activated routed | 6 | 6 |
| Expert hidden dim | 2048 | 3072 |

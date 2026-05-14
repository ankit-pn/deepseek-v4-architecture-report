# Attention Mechanism — The Algebra

## What Are Q, K, V?

Every token generates three vectors from its embedding:

| Vector | Role | Analogy |
|---|---|---|
| **Q** (Query) | "What am I looking for?" | A search query |
| **K** (Key) | "What information do I contain?" | A document title / index |
| **V** (Value) | "What is my actual content?" | The document body itself |

```python
Q = X @ W_Q    # [N, d_k] — query projection
K = X @ W_K    # [N, d_k] — key projection
V = X @ W_V    # [N, d_k] — value projection
```

These are NOT copies. Q, K, V are three different linear transformations of the same input. You cannot reconstruct X from Q.

## The Attention Equation (Single Head)

```python
scores  = Q @ K.T             # [N, N] — similarity matrix
scores /= sqrt(d_k)           # Scale to prevent softmax saturation
scores += causal_mask         # Apply autoregressive mask
weights = softmax(scores)     # [N, N] — attention probabilities
out     = weights @ V         # [N, d_k] — weighted blend of values
```

**Each row** of the weights matrix is a probability distribution summing to 1.

## Multi-Head Attention

Instead of one attention computation, we split the hidden dimension `d` across `h` independent heads:

```python
# Fused: one big matmul
Q = X @ W_Q  # [N, d]

# Then split into h heads
# W_Q is [d, d], but the d output dims are partitioned into h groups
Q = Q.reshape(N, h, d_k).transpose(0, 1)  # [h, N, d_k]
K = K.reshape(N, h, d_k).transpose(0, 1)
V = V.reshape(N, h, d_k).transpose(0, 1)

# Each head computes attention independently
for head in range(h):
    scores[head] = Q[head] @ K[head].T  # [N, N]
    ...

# Concatenate heads back
out = concat(out_0, ..., out_h)  # [N, d]
out = out @ W_O                  # [N, d] — output projection, mixes heads
```

**We don't make copies of X.** We split `d` dimensions into `h` groups of `d_k = d/h`. Each head sees a different `d_k`-dimensional view of the same token. The weight matrices are fused into one big [d, d] projection.

## Why Q Is Computed Every Time (And Only K,V Are Cached)

| Vector | Used by position n? | Needed by future positions? | Cached? |
|---|---|---|---|
| Qₙ | ✅ Yes — to compute attention scores | ❌ Never | No |
| Kₙ | ✅ Yes | ✅ Every future position queries Kₙ | **Yes** |
| Vₙ | ✅ Yes | ✅ Every future position blends Vₙ | **Yes** |

**Q represents the current token's intent.** Without it, every token would attend to the past identically. Q is the mechanism by which a pronoun like "it" can look for noun antecedents, or a verb can look for its subject.

The K and V of position n will be queried by positions n+1, n+2, ..., N. So they must persist. Q is one-time use — computed, used, discarded.

## Prefix Caching: What is Saved and What is Recalculated

When a cached prefix (say 500 tokens) is reused:

```
For old prefix (positions 0..499):    NOTHING — all Q, K, V already done
For new tokens (positions 500..N):    Q, K, V computed fresh

Attention at layer L:
  Q_new @ [K_prefix_cached | K_new]ᵀ  → scores
  softmax(scores) @ [V_prefix_cached | V_new]  → output
```

**Q of the prefix is never recomputed.** It was used once during the original prefill, then discarded. Only K and V persist.

## Standard Attention Configurations

| Type | KV heads | KV cache per token | FLOPs per token |
|---|---|---|---|
| **MHA** (multi-head) | h (e.g., 32) | 32 × 128 × 2B × 2 = 16 KB | High (all heads compute) |
| **GQA** (grouped-query) | g (e.g., 8) | 8 × 128 × 2B × 2 = 4 KB | Medium |
| **MQA** (multi-query) | 1 | 1 × 128 × 2B × 2 = 0.5 KB | Low |
| **MLA** (DeepSeek V3) | latent | ~1 KB | Medium (reconstruct) |
| **CSA/HCA** (DeepSeek V4) | compressed | 576 bytes (FP8) | Lowest |

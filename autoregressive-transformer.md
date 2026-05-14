# Autoregressive Transformer — How Tokens Are Generated

## Two Phases

An autoregressive transformer operates in two distinct phases:

### Phase 1: Prefill

All input tokens are processed in parallel using a causal mask. The causal mask ensures token at position `i` can only attend to positions `0..i`.

```python
# Input: "The capital of France is"  (5 tokens)
# Embeddings: X ∈ R^(5 × d)

# At every layer:
Q = X @ W_Q    # [5, d_k] — one matmul for ALL tokens
K = X @ W_K    # [5, d_k] — one matmul for ALL tokens
V = X @ W_V    # [5, d_k] — one matmul for ALL tokens

scores = Q @ K.T  # [5, 5] — this is the O(n²) step
scores += causal_mask  # upper triangle set to -inf
weights = softmax(scores)  # [5, 5]
out = weights @ V  # [5, d_k]

# Store KV cache for future decode steps
K_cache = K   # kept across layers and time steps
V_cache = V   # kept across layers and time steps
```

**Key insight:** During prefill, we compute Q, K, V for ALL tokens simultaneously. This is efficient because it's a dense matrix multiply. The KV cache is then stored for the second phase.

### Phase 2: Decode

Tokens are generated **one at a time**. Each new token attends to all previous tokens using the cached KV.

```python
# KV cache already has 5 entries from prefill
x_new = embed(generated_token)  # [1, d]

q = x_new @ W_Q      # [1, d_k] — just 1 query
k = x_new @ W_K      # [1, d_k]
v = x_new @ W_V      # [1, d_k]

scores = q @ K_cache.T  # [1, 5] — vector × matrix (O(n), not O(n²))
weights = softmax(scores)
out = weights @ V_cache

# Append to cache
K_cache = concat(K_cache, k)  # now 6 entries
V_cache = concat(V_cache, v)
```

**Why this is fast:** Without KV cache, each decode step would re-prefill ALL previous tokens. With KV cache, each step is just a vector-matrix multiply.

## The Causal Mask

```python
causal_mask = [[   0.,  -inf,  -inf,  -inf,  -inf],
               [   0.,    0.,  -inf,  -inf,  -inf],
               [   0.,    0.,    0.,  -inf,  -inf],
               [   0.,    0.,    0.,    0.,  -inf],
               [   0.,    0.,    0.,    0.,    0.]]
```

Token at position `i` can only see positions `0..i`. Future positions get `-inf` which becomes 0 in softmax.

## Prefix Extension (When User Adds New Prompt)

When a user adds a new prompt to an existing conversation:

1. The full conversation history is sent (client-side)
2. The server **hashes** the prefix to find matching KV cache blocks
3. Only the new tokens get Q, K, V computed
4. The cached K, V for the prefix are loaded from wherever they live
5. New tokens attend to [cached_prefix_K, new_K]

**The prefix's Q, K, V are NEVER recomputed.** Only cached K and V are fetched for it.

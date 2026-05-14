# Mixture of Experts (DeepSeekMoE)

## What Is an "Expert" in MoE?

An expert is just a **small Feed-Forward Network (FFN)** — two linear layers with an activation:

```python
def expert(x):
    h = gelu(x @ W_gate)    # up-project + activation
    return h @ W_down        # down-project back to hidden dim
```

In a **dense** transformer, each layer has ONE big FFN. In an **MoE** transformer, that one big FFN is replaced by many small experts + a router:

```python
# Dense:
output = FFN(x)  # one big FFN, always active

# MoE:
scores = router(x)                    # [N_experts]
top_k = argsort(scores)[-K:]          # pick K experts
output = sum(scores[i] * expert_i(x) for i in top_k)
```

**Key: MoE only replaces the FFN. Attention is unaffected.**

```
Dense Layer:         MoE Layer:
  X                     X
  │                     │
  ├── Attention         ├── Attention  (same!)
  │                     │
  ├── FFN (one big)     ├── Router → pick top-K experts
  │                     │
  └── X'                └── X'
```

## DeepSeekMoE: Two Innovations

### 1. Fine-Grained Expert Segmentation

Standard MoE has a few large experts. DeepSeek splits each expert into many tiny ones:

```
Standard MoE:     [FFN dim 8192] × 8 experts, pick 2
DeepSeekMoE:      [FFN dim 512] × 256 experts, pick 6
```

Benefits:
- More combinatorial variety: C(256,6) vs C(8,2)
- Each expert is more specialized (trained on narrower patterns)
- Same total compute, better capacity utilization

### 2. Shared Expert Isolation

One or more experts are **always activated** for every token, bypassing the router:

```python
output = shared_expert(x) + sum(routed_expert_i(x))
```

**Why:** In vanilla MoE, every expert redundantly learns common knowledge (grammar, basic patterns). Shared experts capture this **once**, freeing routed experts to specialize.

**Ablation proof:** Disabling the shared expert and activating one more routed expert instead **degrades performance** — they capture fundamentally different knowledge.

## How Shared vs Routed Experts Are Determined

**It's a fixed architectural choice, not learned.**

```python
# In config:
K_s = 1      # Number of shared experts (always activated)
N_r = 256    # Number of routed experts (selected by router)

# Expert 0: shared (always on)
# Experts 1..256: routed (top-K selected)
```

| Property | Shared Expert | Routed Expert |
|---|---|---|
| Selection | Static (always activated) | Dynamic (top-K routing) |
| Knowledge type | Common, universal | Specialized, niche |
| Activated per token | All K_s | K (e.g., 6) |
| Router involvement | None | Determines selection |

## Comparison Across Versions

| Model | Total Params | Activated | Shared Experts | Routed Experts | Activated Routed |
|---|---|---|---|---|---|
| V3 | 671B | 37B | 1 | 256 | **8** |
| V3.2 | 671B | 37B | 1 | 256 | 8 |
| V4-Flash | 284B | 13B | 1 | 256 | **6** |
| V4-Pro | 1.6T | 49B | 1 | **384** | 6 |

The drop from 8 → 6 activated routed experts in V4 means each expert is more finely specialized, and fewer are needed per token.

## Auxiliary-Loss-Free Load Balancing

Standard MoE uses an auxiliary loss to prevent routing collapse (all tokens going to the same expert). This conflicts with the main training objective.

DeepSeek's innovation: **dynamic bias adjustment** instead of an auxiliary loss.

```python
# For each expert i, maintain a bias b_i
gating_score_i = sigmoid(x @ W_router_i) + b_i

# After each batch, update biases based on load:
for i in range(N_experts):
    if load_i > ideal_load:    # too many tokens → discourage
        b_i -= learning_rate
    elif load_i < ideal_load:  # too few tokens → encourage
        b_i += learning_rate
```

No gradient interference with the main loss. Allows better performance and better load balance simultaneously.

## V4-Specific MoE Changes

- **Activation function**: Sigmoid → Sqrt(Softplus(.)) for affinity scores
- **Hash routing** for first layers: deterministic routing by token ID (no learning needed for early universal patterns)
- **Removed routing constraint**: No limit on routing target nodes
- **FP4 quantization**: Routed expert weights stored in 4-bit precision

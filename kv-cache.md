# KV Cache Management

## KV Cache Sizing at 1M Tokens

Storage per compressed KV entry in V4 (mixed precision):

| Component | Dims | Format | Bytes |
|---|---|---|---|
| RoPE dimensions | 64 | BF16 (2B) | 128 |
| Non-RoPE dimensions | 448 | FP8 (1B) | 448 |
| **Total** | **512** | **mixed** | **576** |

### Total Accumulated KV Cache

| Model | At 1M tokens | At 10M tokens |
|---|---|---|
| V3.2 (MLA) | ~47.5 GB | ~475 GB |
| V4-Flash (CSA/HCA) | **~3.5 GB** | ~35 GB |
| V4-Pro (CSA/HCA) | **~5.0 GB** | ~50 GB |

For reference, a naive MHA with 32 KV heads at FP8: **~16 GB per layer × 61 layers ≈ 1 TB**.

### Components of V4's KV Cache (V4-Flash, 1M tokens)

| Component | Layers | Entries/layer | Bytes/entry | Subtotal |
|---|---|---|---|---|
| CSA compressed KV | ~21 | 250K | 576 | ~3.0 GB |
| CSA Indexer KV | ~21 | 250K | 192 | ~1.0 GB |
| HCA compressed KV | ~20 | 7.8K | 576 | 90 MB |
| SWA (n_win=128) | 43 | 128 | 576 | 3.2 MB |
| **Total** | | | | **~4.1 GB** |

## Three-Tier Cache Hierarchy

```
         Capacity        Bandwidth      Latency
HBM:     80-192 GB       ~3.35 TB/s     ~1 μs
DRAM:    2+ TB           ~50 GB/s       ~100 ns
NVMe:    10-50+ TB       ~10 GB/s       ~0.1 ms
```

### Tier 1: GPU HBM (Active Requests)

- **Duration:** Lifespan of active request (seconds to minutes)
- **Eviction:** LRU when capacity fills
- **Contents:** KV blocks for requests currently being processed

### Tier 2: CPU RAM (Warm Cache)

- **Duration:** Minutes to hours
- **Capacity:** Hundreds of 1M-token KV caches (2 TB RAM ÷ 5 GB = ~400 for V4-Pro)
- **Restore latency:** ~0.1s

### Tier 3: NVMe Disk (Cold / Shared Prefix)

- **Duration:** Hours to days (configurable TTL)
- **Contents:** Popular shared prefixes (system prompts, common documents)
- **Restore latency:** ~0.3-0.5s at NVMe Gen5

## On-Disk KV Cache Storage

The paper introduces on-disk storage not because KV cache doesn't fit in HBM, but to **avoid re-prefilling** shared prefixes.

**Without on-disk cache:** Every request re-prefills the entire prompt from scratch.
**With on-disk cache:** Popular prefixes are pre-cached at NVMe speeds.

### SWA KV Storage (3 Strategies)

| Strategy | Storage | Compute | Best for |
|---|---|---|---|
| Full caching | High (8× compressed KV) | Zero recompute | Fast NVMe, many hits |
| Periodic checkpointing | Moderate | Recompute tail tokens | Balanced (default) |
| Zero caching | None | Recompute last n_win × L tokens | Limited disk space |

### Why Disk is Fast Enough

Modern NVMe Gen5 at 10-13 GB/s can load V4-Flash's 3.5 GB KV cache in ~0.3 seconds. Compare to re-prefilling 1M tokens through 43 layers, which takes several seconds of GPU time.

## How Prefix Caching Works

```python
def process_request(messages):
    prompt = tokenize(messages)
    prefix_hash = hash(prompt[:matched_prefix_len])

    if prefix_hash in kv_cache_index:
        kv_blocks = load_kv_blocks(prefix_hash)  # from HBM/RAM/disk
        new_tokens = prompt[matched_prefix_len:]
        new_kv = prefill(new_tokens, kv_blocks)   # only new part!
        save_kv_blocks(hash(prompt), new_kv)
        return decode(new_kv)
    else:
        kv = prefill(prompt)  # full prefill
        save_kv_blocks(hash(prompt), kv)
        return decode(kv)
```

**The prefix's Q is never recomputed.** Only K and V persist. Q is one-time use.

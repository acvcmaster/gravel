# Qwen4-35B-A3B text decoder: forward-pass spec

Source facts come from code or checkpoint headers. **Derived** means worked out from that code; **inferred** means the
source does not state it.

## Sources

- Transformers commit `7278b7e1d0c0736a29b031aac2cfd7c72b92b025`: `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
  and `configuration_qwen4_moe.py`, generated from `modular_qwen4_moe.py`, which inherits from `qwen4_exp`. Also
  `cache_utils.py`, `masking_utils.py`, `modeling_layers.py` (MTP), `generation/candidate_generator.py`.
- Checkpoint: `Qwen/Qwen4-35B-A3B` `config.json`, the index and safetensors headers.
- Basalt, unpinned HEAD: `docs/precision/qwen4-35b-a3b.md` and others. Used for cross-checking only.

## Top level

H=2048, 40 layers, vocab 248320, eos 248044. `layer_types` `full_attention` is remapped to `indexed_attention`, so QSA
sits at layer idx 3, 7, ..., 39 and the other 30 layers are GDN.

```
E = embed_tokens[id]                  # [248320,2048], no scaling or norm
X = concat(E,E,E,E)                   # 8192, hc_count=4 streams
for each layer: X = layer(X)
y = hyper_connection_mixer(X)         # 2048
logits = lm_head(y)                   # [248320,2048], no bias, untied
```

There is no separate final norm.

## NVFP4 routed-expert tensors (`RadixArk/Qwen4-35B-A3B-NVFP4`)

For each `model.language_model.layers.L.mlp.experts.E.{gate,up,down}_proj`:

| Tensor | Type | gate / up | down |
|---|---|---|---|
| `weight` | U8, packed codes | `[512, 1024]` | `[2048, 256]` |
| `weight_scale` | F8_E4M3, per 16 values | `[512, 128]` | `[2048, 32]` |
| `weight_scale_2` | F32 scalar | global | global |
| `input_scale` | F32 scalar | activation scale for W4A4 paths | same |

`value = e2m1(code) * e4m3(weight_scale) * weight_scale_2`, low nibble first (verified, see `gravel_model::nvfp4`).
1.6875 MiB per expert excluding scalars. Other text tensors are BF16, except the I64 `layer_multipliers`,
`ngram_heads_vocab_sizes` and `ngram_heads_offsets`. The n-gram table is FP8 E4M3 with one F32 scale of shape `[1]`,
`ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` concatenated on dim 0 (verify `shard_N` shapes from headers).

## Norms

- `RMSNorm(x)`: computed in fp32. `x * rsqrt(mean(x²)+1e-6) * (1+w)`. With `group_size=2048` it applies per stream over the
  8192-dim vector.
- `RMSNormGated`: on GDN output, per 128-dim head. `w * x*rsqrt(mean(x²)+1e-6) * sigmoid(z)`: `w` multiplies directly, with
  no `1+`.

## Decoder layer order

```
if idx==1: X += PLE(X, ids)           # ple_layer_ids=[2] is one-indexed
x,iw = attn_HC(X); y = attn(x);  X = X + concat_s(y*iw[s])
x,iw = mlp_HC(X);  y = MoE(x);   X = X + concat_s(y*iw[s])
```

## Hyper-connection (`GatedResidual`, rank 256)

```
N  = hc_norm(X)                       # per stream; (1+w) with w of size 8192
a  = silu(down(N)/4)                  # [256,8192]
g  = sigmoid(up(a))                   # [8192,256], reshape to 4×2048
x  = mean_s(g_s ⊙ N_s)                # 2048
iw = 2*sigmoid(inject(N)/4)           # [4,8192]; absent on the final mixer
```

The residual adds to the unnormalized X.

## PLE / n-gram embedding (layer idx 1 only)

Heads: `(ngram_size-1)*heads_per_ngram` = 16; head dim 128. No unigram.

Multipliers (seed defaults to 1234, absent from `config.json`; computed values match the checkpoint's `layer_multipliers`):
`[23703573157769, 20109073645365, 8052911324071]`.

Head sizes, consecutive primes after `ngram_vocab_size_base-1` (computed; compare to the checkpoint's
`ngram_heads_vocab_sizes`):

```
10000019 10000079 10000103 10000121 10000139 10000141 10000169 10000189
10000223 10000229 10000247 10000253 10000261 10000271 10000303 10000339
```

Offsets are cumulative sums. Total 160003086, padded to a multiple of 512 = 160003584 rows × 128. `split_ngram_parts` is
checkpoint layout only: the hash ignores shards.

Hash for the token at position p: `t0` is the current token. `t_s` is the token s back, replaced with EOS if the position
precedes the sequence start or if any of positions p-s..p-1 is EOS.

- Heads 0–7: `mix=t0*m0 ^ t1*m1`
- Heads 8–15: `mix=t0*m0 ^ t1*m1 ^ t2*m2`
- `row[h]=offset[h] + mix % prime[h]`

Products stay below 2^63, so u64 arithmetic is safe (derived). Read cost: 16 rows per token, concatenated in head order to
give `emb` (2048).

```
K = norm_key(key_proj(emb))           # key_proj [8192,2048], reshape 4×2048
V = value_proj(emb)                   # [2048,2048]
Q = norm_query(X)                     # reshape 4×2048
d = sum(K_s*Q_s)/sqrt(2048)
g = sign(d)*sqrt(max(|d|,1e-6))
G_s = sigmoid(g_s)*V
out = G + silu(conv(norm_conv(G)))    # G flattened to 8192
```

The conv is depthwise causal over 8192 channels, kernel 4, dilation 3, weight `[8192,1,4]`; `w[3]` multiplies the current
input: `out[t]=Σ_i w[i]*x[t-(3-i)*3]`. History: 9 rows of **normalized** G, zero-initialized.

## Gated DeltaNet

Key heads 16×128, value heads 32×128. Projections from x: `in_proj_qkv` to 8192, `in_proj_z` to 4096, `in_proj_b` to 32,
`in_proj_a` to 32. Conv on qkv: depthwise causal, kernel 4, zero left-padded, then silu. Split as Q(2048), K(2048), V(4096).

```
β = sigmoid(b)
g = -exp(A_log)*softplus(a+dt_bias)   # fp32
q,k → repeat_interleave ×2 to 32 heads
q = l2(q); k = l2(k)                  # x*rsqrt(sum(x²)+1e-6)
q /= sqrt(128)
```

Per token and head, fp32, `S` of shape `[32,128,128]` (head, k_dim, v_dim), initial zeros:

```
S *= exp(g)
m  = kᵀS
S += k ⊗ ((v-m)*β)
o  = qᵀS                              # read after the update
```

Output: `out_proj([2048,4096])( gatedNorm(o, z) )`.

For multi-token input, `torch_chunk_gated_delta_rule` (chunk 64, UT solve) is the same recurrence in closed form; treat as
mathematically equal, not bitwise (inferred).

State: `S` 2 MiB per layer, 60 MiB over 30 layers. Conv history: HF stores 4 rows, only 3 are read. HF keeps conv history in
the input dtype; Basalt's precision notes say fp32. `mamba_ssm_dtype` is unused; fp32 is hard-coded in the rule.

## QSA attention

Projections from x: `q_proj` 8192 → 16×(256 query + 256 gate); `k_proj`, `v_proj` 512 → 2×256 each; `o_proj` `[2048,4096]`.

RoPE: θ=1e7, dim=64. `inv_freq[i]=θ^(-2i/64)`, i<32. cos and sin are 32 values, each duplicated to 64. Applied to the first
64 dims after norm: `(a,b) → (a cos - b sin, b cos + a sin)`, a and b the two 32-dim halves. For text the mRoPE interleave
has no effect. HF computes `position.float()*inv_freq` in fp32, then casts cos/sin to x's dtype.

- `Q = rope(q_norm(q))`, `K = rope(k_norm(k))`, per head; V not normalized.
- K and V are appended to the cache **before** selection.
- Each KV head serves 8 query heads.
- `scores = QKᵀ/16`, softmax over selected cells in fp32, then `A*V`.
- `out=o_proj(flatten(A)*sigmoid(gate))`.

KV cache: K and V each `[B,2,T,256]`: 2048 B per token per layer at BF16, 20,480 B per token over 10 layers.

Indexer: `index_qk_proj` `[640,2048]` gives 4 q heads and 1 k head, each 128-dim. `q=rope(q_layernorm(q))`. Raw `k` is grouped
with its cos/sin in 4-token groups. On group completion `K_g=k_layernorm(mean(k_0..3))`, then RoPE using the **first**
token's cos/sin; stored in `[B,ceil(T/4),128]`.

Selection, c = count including the current token:

```
score[g] = Σ_heads relu(q_h·K_g) / sqrt(128)     # fp32
visible: g < floor(c/4)
take top min(2048/4=512, visible) groups, expand each to 4 cells
plus tail: cells 4*floor(c/4) + {0,1,2} that are < c
```

At most 2051 cells per query. Attention covers all history until there are more than 512 complete groups. When c%4==0 there is
no tail, so the current token is attended only if its group wins top-k. Top-k order does not matter (derived).

## MoE

```
logits = x·gate.weight                # [256,2048]
p = softmax(logits)                   # fp32
top 8, p /= sum(p)                    # norm_topk_prob defaults True
expert e: gate,up = chunk(gate_up[e]·x)   # gate_up_proj [256,1024,2048]
          out_e = down[e]·(silu(gate)*up) # down_proj [256,2048,512]
shared:   sh = down·(silu(gate·x)*(up·x)) # 512-wide
result = Σ p_e*out_e + sigmoid(shared_expert_gate·x)*sh   # gate [1,2048]
```

The NVFP4 checkpoint splits `gate_up_proj` into `gate_proj` and `up_proj` per expert.

## MTP (drafts only)

`fc_embedding`=`e_proj`, `fc_hidden`=`h_proj`, `pre_fc_norm_embedding`=`enorm`, `pre_fc_norm_hidden`=`hnorm`.
`e=embed(id[N+1])`, `h` = the 8192-dim output of the last decoder layer at position N, before the mixer.

```
X' = concat_s( h_proj(hnorm(h)_s) + e_proj(enorm(e)) )
X' = QSA decoder layer at position N+1, with its own cache
y  = mtp.hyper_connection_mixer(X')
logits = shared lm_head(y)            # no post-norm
```

No MTP PLE tensors. The block carries `self_attn.indexer.*`; its KV and indexer state must be fed every token, including in
prefill.

## Per-sequence state

| Item | Shape | Rollback by truncation? |
|---|---|---|
| Position, valid count | scalar | Yes |
| QSA K, V (×10) | 2×256 per token | Yes, cut cells |
| Compressed keys (×10) | 128 per 4 tokens | Yes, cut to floor(n/4) |
| Raw indexer tail (×10) | n%4 raw keys; first token's cos/sin | **No** |
| GDN `S` (×30) | 32×128×128 fp32 | **No** |
| GDN conv (×30) | 8192×3 | **No** unless inputs are retained |
| PLE conv (layer 1) | 8192×9 | **No** unless retained |
| N-gram context | last 2 tokens (EOS-filled) | Derivable from tokens |
| MTP KV + indexer tail | same as QSA | Same as QSA |

## Prefix reuse

Snapshot and commit rather than invert. Restore the longest checkpoint at p ≤ common token prefix (`S`, conv histories, n-gram
context, indexer tails), truncate cells to p and compressed keys to floor(p/4), replay tokens from p. In a speculative window,
state commits replay only accepted rows, so rejected drafts never touch committed state.

## Unresolved

- Where BF16 rounding occurs for bit-exact output: HF behaviour is only implicit in its casts.
- Basalt notes that its MTP layer's "attention has no indexer" and limits its window. The checkpoint and HF have an indexer.
  Follow HF.
- Basalt initializes `ple_prev` to -1; HF uses EOS. Use EOS.

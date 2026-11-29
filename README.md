# maya-minimax-kernel

Kernel and engine work for **MiniMax-M3.1-Flash** on Apple Silicon, built around
[project-maya](https://github.com/Franzferdinan51/project-maya)'s Metal engine
(M5 Max, 128 GB). Two tracks live here:

1. **A fused MoE kernel** (below) — a purpose-built Metal kernel for the MoE
   block, derived from the Qwen Strata kernel work. Correct and measured; not
   yet the engine's default path.
2. **The sparse-attention patch set** (`ggml-sparse-msa.patch`) — the fused
   block-sparse attention kernel the Maya mm3 engine actually ships with,
   plus its Q4_0 KV-cache variant. This is the live track; results in
   [SPARSE-ATTN-RESULTS.md](SPARSE-ATTN-RESULTS.md).

The engine-side changes (graph fusion, the Q4 gates, speculative sampling,
serve policy) live in project-maya itself; this repo holds the kernel
artifacts and the measured record.

## Current state (2026-11-28)

The stock engine this work started from decoded at ~19.7 tok/s. After the
2026-11-28 program, the shipping Maya build (main `6c7f8a9f`) measures:

| workload | result |
|---|---|
| decode, chat context | **23.1 tok/s** |
| prefill @ 53.5K tokens | **176.7 tok/s** |
| decode @ 53.5K context | 15.2 tok/s |
| prefill @ 125K tokens (Q4 KV) | **108.7 tok/s** |
| decode @ 125K context (Q4 KV) | 10.8 tok/s |
| DSpark speculative decode | 19.0 tok/s — still loses to serial (below) |

What shipped, in order:

- **Cross-layer graph fusion** — layers chained into one ggml graph instead of
  a commit per layer, with a byte-aware commit barrier
  (`MAYA_MM3_FUSE_MB`, default 3072 MiB) so long-context prefill graphs can't
  outgrow Metal memory mid-prefill.
- **Fused block-sparse attention** (`ggml_sparse_msa`, in
  `ggml-sparse-msa.patch`) — MiniMax's attention is block-sparse by design
  (an indexer picks 16 blocks of 128 tokens per query); the engine originally
  ran it dense with a mask. The fused kernel gathers only the selected blocks:
  prefill 336 tok/s @ 1.7K tokens (vs 293 dense), decode 17.0 @ 10.6K context
  (vs 2.5 dense). Fixture parity rel L2 4.3e-05.
- **Q4_0 KV cache** (`MAYA_MM3_KV_Q4`, same patch) — caches at ~35 KB/token
  instead of ~123 BF16. 131K context OOM-died on BF16; with Q4 it runs
  (numbers above). ~11% slower at short context, so it is a capacity tool and
  stays opt-in.
- **Speculative sampling for DSpark** (engine-side, opt-in via
  `spec_sample=1`) — the drafter is reference-exact (checked against a torch
  fixture) and propose costs only ~23 ms/round, but verification is the wall:
  ~35 ms + ~12.5 ms per draft row, and under the serve's top-k/top-p sampling
  the sampling-correct acceptance (34%) runs below the greedy-match rate
  (48%). Also shipped alongside: draft taps as graph outputs instead of
  commit barriers (draft-loaded serial 17.2 → 18.5 tok/s) and the confidence
  floor default 0.7 → 0.3. Net: speculation still loses to the 23.1 serial
  path on this engine, and the serve rests with DSpark off. The remaining
  lever is a small-row path for `mul_mat_id` — a few-row MMA verify kernel
  for the dense side was ported and A/B-tested and changed nothing, because
  verify cost sits in the MoE path it doesn't cover.

## The fused MoE kernel

### Why

Measured on an M5 Max (128 GB), the stock engine decoded at **19.65 tok/s**
while reading ~2.5 GB of expert weights per token — about 9% of peak memory
bandwidth. The MoE block runs as ~20 separate ggml ops per layer (three
`mul_mat_id` passes, a separate swiglu_oai pass, a 7-add expert sum). The
bottleneck is kernel structure, not the model.

### What the kernel does

Two dispatches per MoE layer replace the whole block:

- `kernel_moe_mm3_gate_up_swiglu` — gate + up IQ1_S dequant-matvec fused, swiglu_oai applied in-register, writing the hidden activations once.
- `kernel_moe_mm3_down_sum` — down dequant-matvec with the router-weighted expert sum folded in.

**Expert balance:** threadgroups slice the output rows uniformly and every threadgroup loops all k routed experts itself, so routed load spreads evenly by construction — no threadgroup waits on a hot expert.

### Model geometry (from the GGUF)

60 layers (3 dense lead, 57 MoE), hidden 6144, expert FF 3072, 128 experts, top-4, swiglu_oai alpha 1.702 / limit 7.0. Experts are **not** one format: the pack mixes IQ1_S (50 B / 256 values) with per-layer IQ2_XXS bumps (66 B / 256) on the sensitive matrices — gate/up/down can differ within a single layer, and the kernels cover every pairing.

### MoE kernel status (2026-11-21)

Correct and fully general, at par on plain decode. The expert-major window
revision is built and measured (below): ahead of stock in the 2026-11-21
serve A/B, with an honest caveat about cross-day stock variance.

- Parity: F32 fixture PASS (prompt rel L2 4.24e-05, sliced prompt 4.234e-05,
  greedy continuation bitwise). The engine's divergence harness verdict:
  A-consistent - the batched verify path is token-exact under forced
  rejections; batched-vs-single logits differ only at the 6.2e-05 batching
  scale. All 57 MoE layers fuse (mixed IQ1_S/IQ2_XXS included).
- Batched verify windows: the fused ops now take T rows (decode T=1, DSpark
  verify windows, prompt slices up to T=32; larger prefill slices keep
  ggml's batched mul_mm path, which is faster there).
- Plain decode, same harness/prompt: fused 19.34 tok/s vs stock 19.86.
- Speculative serve (counting prompt, 256 tokens, DSpark on): fused 39.33
  tok/s vs stock 43.94. The fused window kernel LOSES ~11% here: it
  re-dequantizes each expert row once per token row, while ggml's
  mul_mat_id amortizes dequant across the window.
- Expert-major window kernel LANDED (2026-11-21) for the gate/up pass:
  grid over (expert, row), each weight row dequantized once into registers
  and reused across every window slot that selected the expert. Selected
  for 1 < T with T*k <= 128; T == 1 keeps the token-major kernel, and the
  per-lane accumulation order is unchanged, so outputs are bitwise
  identical (fixture parity numbers unchanged, divergence still
  A-consistent). The down pass is still token-major.
- Speculative serve A/B, 2026-11-21 (counting prompt, 256 tokens, DSpark
  on; 6 interleaved runs per side, medians): fused 39.71 tok/s vs stock
  36.73 - fused ahead by ~8%, every fused run ahead of every stock run.
  Plain decode at par (fused 19.66 vs stock 19.78, medians; the T == 1
  path is unchanged). Caveat: stock benched 43.94 on 2026-11-20 under a
  different machine state, while fused is cross-day consistent
  (39.33 -> 39.71), so the isolated expert-major gain over the v1 window
  kernel is ~1% at DSpark window sizes - expert collisions are rare at
  T ~ 5-8, so there is little repeated dequant to amortize. The remaining
  levers are an expert-major down pass and wider windows.
- Physical bound for this pack: ~7.2 GB of weights move per token
  (lm_head ~1.0 GB, shared experts ~2.2 GB, routed ~2.5 GB at top-4), so
  single-token decode caps near bandwidth; 50-100+ tok/s runs through
  speculation yield, not through the plain path.

## What's next

- ~~A small-row `mul_mat_id` path~~ — investigated and closed
  2026-11-28: the matrix path is slightly worse at 8-31 rows, and the
  verify slope is IQ dequant plus per-(token, expert) traffic with no
  expert reuse to exploit. Speculative decoding cannot beat the 23.1
  tok/s serial path on this engine and model; a DFlash2-class drafter is
  the only lever left, and it is a drafter problem, not a kernel one.
- ~~Expert streaming~~ — shipped 2026-11-28 (Maya main, opt-in
  `MAYA_MM3_POOL_GB`): the GLM ExpertPool serves mm3, fixture-exact,
  warm decode 19.1 tok/s at a 68 GiB budget. It buys headroom, not
  speed. A 256K attempt with pool + Q4 KV still ran out of memory at
  ~147K tokens: the indexer key cache (BF16, ~61 KB/token) is the
  remaining wall, and quantizing it is the next lever for 256K.
- A Strata port of the whole stack, following the DeepSeek engine
  transplant precedent — the MiniMax family registration landed in the
  local Strata tree 2026-11-28 (setup tables, set recognition, fit
  rules); the strata-mm3 engine transplant itself remains.
- 256K, second attempt: the indexer key cache is Q4_0 now too
  (MAYA_MM3_IKC_Q4), so no cache grows in BF16. 150K context is
  PROVEN (148,410-token prefill at 133.4 tok/s, decode 9.89 tok/s,
  pool + both Q4 caches). Cross-layer indexer reuse
  (MAYA_MM3_IKC_SHARE=2) adds +7.2% prefill and decode at 53K,
  shipped opt-in. The block-summary two-stage scan is the remaining
  idea for making the indexer scan sub-linear.

## Files

- `ggml-sparse-msa.patch` — the shipping sparse-attention + Q4 KV patch for
  project-maya's ggml chain.
- `ggml-mm3-fused.patch`, `moe_mm3.metal` — the fused MoE kernel.
- `SPARSE-ATTN-RESULTS.md` — the measured record, addendum by addendum.
- `INDEXER-PROTOTYPE.md`, `DESIGN.md`, `PRIOR-ART.md` — design notes.

## Credits

Built on [ggml](https://github.com/ggml-org/ggml) (MIT) and the project-maya Metal engines. MiniMax-M3.1-Flash is MiniMax's model; the Maya GGUF quants are peasantsmith's.

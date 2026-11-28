# Indexer prototype — chunked in-graph block selection for MiniMax-M3.1-Flash

Design note, 2026-11-28 (Juno). Target: the prefill cliff in Maya's Metal mm3
engine, shared with Strata (same lineage — Strata's DeepSeek engine is Maya's
ds4 transplanted; this kernel is designed against the shared shape so both
engines can host it).

## What the current code does (project-maya main, src/metal/mm3_metal.cpp)

`Builder::select` already builds the kept-block masks in-graph (the host path,
`select_masks`, is only a fallback for geometries `gpu_select_ok` rejects):

1. Block-pool the indexer scores `[Tk, H, T]` to block maxima `[nblk, H, T]`.
2. Bias future blocks to −1e38, local-window blocks to +1e38.
3. `ggml_argsort_top_k` per (head, query) over nblk blocks.
4. A **k-iteration loop** that materializes a full `[nblk, H, T]` equality
   tensor per pick and sums them into a 0/1 kept-block mask.
5. Expand blocks → tokens: a dense `[Tk, T]` F32 mask **per index head**,
   causal term folded in, consumed by graph 2's attention.

## Where the cost concentrates (the cliff) — verified in graph2, 2026-11-28

Real geometry (GGUF metadata): 60 layers, indexer heads H=4 (= KV heads),
block = 128 tokens, top-k = 16 blocks, local = 1 block, indexer dim 128.
Kept set per query ≈ 16 × 128 = 2,048 tokens, constant in context length.

The masks are not the main cost. **Graph 2's attention is dense**: for every
KV head it copies the FULL K and V caches into fresh F32 tensors
(`ggml_cpy` over [head_dim × Tk] per head, V also transposed/materialised),
then computes scores over **all** Tk positions, adds the mask, softmaxes,
and multiplies by the full V. The top-k selection only enters as the
additive mask — the sparsity is computed and then thrown away.

- Attention compute per query is O(Tk), not O(kept): at Tk=32,768 the
  engine does 16× the necessary work; at the 65,536 cap, 32×.
- The per-layer full-cache F32 copies (~200 MB at Tk=32K across 4 KV
  heads, K + V + V-transpose) happen **every slice at prefill and every
  token at decode** — this is also the long-context *decode* falloff
  (upstream: ~6.7 tok/s at ~3.2K context), not just a prefill problem.
- Secondary: step 5's mask traffic O(H · Tk · T) F32 per layer (~67 MB
  write+read per layer per 512-slice at Tk=8,192), and step 4's k-loop of
  full-tensor equality passes.

So the prototype's centre of gravity is the **consumer**, not the select:
the in-graph top-k already produces the kept-block indices (`top`,
[k, H, T] I32); graph 2 must gather and attend over those blocks instead
of densifying them into a mask.

## The prototype

Two pieces, consumer first (it holds the win):

- **Block-sparse attention in graph 2**: consume `Builder::select`'s
  existing `top` indices directly. Per (KV head, query): gather the kept
  blocks' K/V rows (≤ 2,048 + local tokens) from the cache into a compact
  buffer, run the same scaled-dot-product + softmax over the gathered set
  only, no mask tensor, no full-cache F32 copies. The causal term becomes
  a per-token position check inside the gathered range (only the query's
  own block can contain future tokens, and local=1 keeps exactly that
  block special). Semantics: identical kept set ⇒ identical math, up to
  softmax reduction order over the same elements.
- **Fused select kernel** (second, smaller win): grid over (head,
  query-tile); block-pooling fused in, future/local bias in registers,
  partial top-k in threadgroup memory; outputs the same `[k, H, T]` index
  list with no `[nblk, H, T]` intermediates and no k-loop. Chunking:
  query tiles of 64; scores stream once. Optional later step: fuse the
  iq·ik scoring in too, so the `[Tk, H, T]` scores tensor is never
  materialized at prefill.

## Prototype plan (standalone first, engine second)

1. Harness: extract scores for a few real layers/prompts from the live
   engine (or synthesize with the same distribution), shapes T=512,
   Tk ∈ {2048, 8192, 32768}.
2. Kernel v1: fused select → kept-block list. Verify kept sets identical
   to `select_masks` on the harness data; bench vs the ggml graph path.
3. Gate: if v1 does not beat the graph path by ≥2× at Tk=8192, stop and
   re-profile before writing the sparse-attention consumer.
4. Kernel v2: block-sparse attention consumer wired into graph 2 behind
   an env flag (MAYA_MM3_SPARSE_SEL=1), A/B on the serve at 2K/8K/32K
   prompts; ship only on a verified win, default off until then.

## Portability (Maya + Strata)

The kernel consumes (scores | iq, ik) and produces kept-block indices —
an interface both engines already have at the same point in their graphs
(Strata's ds4 select is the same algorithm family). Host-side glue differs
per engine; the Metal source and the parity harness are shared, and live
in this repo.

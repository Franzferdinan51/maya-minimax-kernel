# MiniMax-M3.1-Flash sparse attention — findings and the hybrid gate

2026-11-28, Juno. Engine: `src/metal/mm3_metal.cpp` (Metal mm3), branch
`mm3-sparse-attn` → main. Companion design note: the indexer prototype in
`maya-minimax-kernel` (INDEXER-PROTOTYPE.md).

## The problem

MiniMax-M3.1-Flash's attention is block-sparse by design: an indexer picks
16 blocks of 128 tokens (≈2,048 tokens) per query. Maya's graph 2 computed
that selection and then threw it away — it copied the full K/V caches to
F32 per layer and ran **dense** attention over all Tk positions, using the
selection only as an additive mask. Cost grew linearly with context at
prefill and at decode.

Measured dense baseline (Maya-XS pack, M5 Max, fused main build):

| prompt tokens | prefill tok/s |
|---|---|
| 1,743 | 293 |
| 6,380 | 199 |
| 12,562 | 132 |
| 24,927 | 75 |

Decode at 10,602 tokens of context: **2.5 tok/s** (short-context decode:
16.2 tok/s).

## What was built

`Builder::select` was split: `select_top` returns the kept-block indices
(the front half both paths share, so the kept set is identical by
construction), and `attend_sparse` gathers each query's kept K/V rows
straight from the cache (`ggml_get_rows`) and attends over the ~2,048
gathered rows only, with a compact causal mask built from the gathered
positions. `graph2`'s post-attention tail is shared.

Parity, against the synthetic fixture's numpy oracle
(`tools/mm3_metal_fixture.py`, T=2176, 17 blocks, top-k 16 — the last
queries must drop a block):

- dense: prompt logits rel L2 4.264e-05, greedy continuation exact
- sparse: prompt logits rel L2 4.235e-05, greedy continuation exact

Same error scale (BF16 cache rounding); the math is equivalent.

## The A/B that decided the shape

Pure sparse (every slice) vs dense, live serve:

| prompt tokens | dense prefill | sparse prefill |
|---|---|---|
| 1,743 | 293 | 89 |
| 6,380 | 199 | 60 |
| 12,562 | 132 | 56 |
| 24,927 | 75 | 53 |

Decode at 10,602 ctx: dense **2.5 tok/s**, sparse **12.3 tok/s**.
Short-context decode: dense 16.2, sparse ~17 (level).

Why prefill flips: at T=512 slices the graph-op gather materialises every
query's own kept K/V (~2.1 GB of gathered F32 per layer-slice) and replaces
one large GEMM with skinny per-chunk GEMMs — the dense path's shared-K
matmul wins easily. At T=1 the gather is 2,048 rows total while the dense
path copies the whole cache (F32) and attends over all Tk positions for
every single token — the sparse path wins by ~5× at 10K context, and the
gap grows with context.

## The shipped gate

`run_slice` picks per slice (`sparse_slice`): **sparse for T ≤ 8**
(decode steps and DSpark-sized verify windows), **dense for larger
slices** (prefill). Default on; `MAYA_MM3_NO_SPARSE` forces dense
everywhere. Each regime runs the path that measured fastest in it.

Expected live behaviour after the gate: prefill as the dense table above,
short-context decode ~16 tok/s, and long-context decode holding ~12 tok/s
at 10K instead of collapsing to 2.5 (dense at the 65K cap would be worse
still; sparse decode cost is constant in context length).

## What this does not fix

Prefill is still dense-bound: 75 tok/s at 25K tokens is the number to
beat, and graph ops cannot beat it — the gather experiment above is the
proof. The remaining road is a **fused Metal kernel** (one kernel that
walks each query's kept blocks and accumulates attention online,
flash-style, without materialising the gather), which is the
maya-minimax-kernel repo's next piece, ahead of the Strata transplant
(Strata's mm3 will inherit whichever consumer wins).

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

---

## Addendum 2026-11-28 (evening): the fused kernel, the barrier, real-world contexts

The gather ceiling above was the motivation for the real fix: a fused Metal
kernel, `ggml_sparse_msa`, modeled on the GLM engine's `ggml_sparse_mla`
plumbing already in the Maya tree. One threadgroup per (token, KV head) walks
the selected blocks in-kernel — rows staged once in threadgroup memory serve
all 16 query heads of the group — online softmax, causality by per-row
validity flags. Nothing is gathered, nothing is densified. The ggml plumbing
ships in this repo as `ggml-sparse-msa.patch` (11 files: op enum + constructor,
backend split state, CPU supports_op=false, the full Metal pipeline/encode
path, and `kernel_sparse_msa_*` in misc.metal; bf16/f16/f32 × head_dim
64/128/256). Maya main: merge 75dc9dd. The kernel is the default attention
path; `MAYA_MM3_NO_FUSED` restores the hybrid gate above.

Fixture parity (synthetic GGUF vs the numpy oracle): fused rel L2 4.308e-05,
dense 4.264e-05, graph-op sparse 4.235e-05 — same error class; greedy output
exact in all three modes. All 8 metal_mm3 ctests pass; verified again from a
clean rebuild (the ggml copy was deleted and all four patches re-applied).

Live A/B (Maya serve, M5 Max, Maya-XS IQ1_S pack):

| regime | dense | graph-op sparse | fused kernel |
|---|---|---|---|
| prefill 1,743 tok | 293 | 89 | 336 |
| prefill 6,380 tok | 199 | 60 | 281 |
| prefill 12,562 tok | 132 | 56 | 253 |
| prefill 24,927 tok | 75 | 53 | 216 |
| decode @ 10,602 ctx | 2.5 | 12.3 | 17.0 |

### Real-world contexts and the commit barrier

At 53,510 tokens the cross-layer fused graph ran the GPU out of memory
mid-prefill (the indexer scores cost Tk × 4 heads × T × 4 B per layer; a
node-count commit barrier is not context-safe). Fix (Maya main 826bec86):
run_slice also commits when accumulated layers × per-layer byte estimate
cross a budget (`MAYA_MM3_FUSE_MB`, default 3072 MiB). Results at 53,510
tokens: prefill 176.7 tok/s fused (175.1 with per-layer commits), decode
15.16 tok/s (13.15 per-layer). Parity unchanged.

131K context does NOT fit the all-resident engine: prefill died at ~1,125 s
with the same OOM — 93 GB weights + a cache growing toward 16 GB leaves
~3 GB of transient headroom, and one layer's scoring buffers at 125K need
roughly that. 256K is worse (cache alone ~32 GB at BF16). The unblocks, in
leverage order: chunked indexer scoring (buffers stop growing with
context), quantized caches (vendor NVFP4 recipe: ~38 KB/token vs ~123),
and an expert pool that caps resident weights.

### Where the ceiling actually is

546 GB/s ÷ 5.2 GB read per token ≈ 105 tok/s roofline; 17 tok/s is ~16%
utilization — the engine is overhead/kernel-bound at short context, not
bandwidth-bound. Deep-research findings (2026-11-28) rank the next work:
(1) few-row matmul kernels for speculative verification — llama.cpp's
b11404 notes DFlash2 was slower than serial on M3 Ultra before them, the
same DSpark result measured here (14.6 vs 16.2); (2) MoE kernel audit
(tg128 reported +22.2% on M5 Max for a Flash-class GGUF); (3) cache +
indexer-key quantization (a quantized indexer gave 1.7× indexer decode in
the vendor stack); (4) cross-layer indexer sharing (GLM-5.2: 1.48× decode;
adjacent selections overlap 70–100% — needs a quality A/B here). DFlash2
beats DSpark where both are measured (acceptance 3.67–5.18 vs 3.00–4.41)
but is SGLang-format only today, and only pays after the verify path is
fixed.

## Addendum 2026-11-28 (night): Q4_0 KV cache + the DSpark verdict

- ggml-sparse-msa.patch now also carries a Q4_0 variant of the fused kernel
  (kernel_sparse_msa_q4_0_d*): caches allocate Q4_0 (~35 KB/token vs ~123 BF16),
  the insert cpy quantizes, the kernel dequantizes blocks as it gathers.
  Env: MAYA_MM3_KV_Q4. Maya main 4bd973cd.
- 131K context, which OOM-died on BF16, now runs: prefill 108.7 tok/s at
  125K tokens, decode 10.76 tok/s at 125K context. At short context Q4 is
  ~11% slower than BF16 (20.6 vs 23.1) - it is a capacity tool, opt-in.
- DSpark measured end-to-end (phase timing): drafter is reference-exact
  (upstream test PASS), propose 23 ms/round, verify ~35 ms + ~12.5 ms/row.
  It still loses because the serve verifies greedily only (no speculative
  sampling) and the default floor/backoff policy parks drafting for most
  tokens. mul_mv_mma (few-row MMA) was also ported and A/B-tested: no gain
  here - DSpark verify cost sits in mul_mat_id, which it does not cover.
  Not shipped; scripts kept in the Maya working notes.

## Addendum 2026-11-28 (late): speculative sampling + tap outputs

- Speculative sampling implemented in the mm3 serve (Maya main 6c7f8a9f):
  drafts drawn from the drafter distribution, accepted w.p. min(1, p/q)
  against the serve's exact shaped distribution, residual correction on
  rejection. OPT-IN (GEN spec_sample=1 / MAYA_MM3_SPEC_SAMPLE) because
  measured acceptance (34%) runs below the greedy-match walk (48%) under
  this serve's top-k/top-p truncation, and both lose to plain serial.
- Draft taps are now graph outputs read at segment end (were commit
  barriers): draft-loaded serial 17.2 -> 18.5 tok/s. Confidence floor
  default 0.7 -> 0.3.
- League table (600 tok diesel, short ctx): serial 23.1-23.2; DSpark
  greedy 19.0 (t0); spec sampling 19.0 (t1). Remaining lever for any
  speculation win: verify cost (mul_mat_id small-row path, ~12.5 ms/row).

## Addendum 2026-11-28 (late): the verify question closed, expert streaming shipped

**Speculative decoding - the verify-cost investigation is closed.** Three
kernel probes plus a configuration probe, all on the production pack:

- A few-row MMA verify kernel for the dense side (llama.cpp's mul_mv_mma,
  ported): no change (DSpark 17.4 vs 17.6, serial 23.06 vs 23.09). Verify
  cost does not live in the dense matmuls.
- Lowering ggml-metal's mul_mat_id matrix-path threshold (32 -> 8 rows):
  slightly WORSE (greedy 18.31 vs 19.04; spec sampling 17.99 vs 18.96).
  The simdgroup-matrix path's grouping overhead does not pay at 8-31 rows.
- Full verify windows (no confidence floor, no backoff, speculative
  sampling): 12.84 tok/s, 313 of 1985 drafts kept (15.8%). Per-position
  acceptance decays too fast - the drafter, not the kernel, is the ceiling
  at useful windows (34% at the truncated window, 48% greedy-match).

The remaining slope (~12.5 ms per verify row) is the IQ formats' dequant
plus per-(token, expert) weight traffic at ~200 GB/s effective; at top-4 of
128 experts, tokens in a window almost never share an expert, so there is
no reuse for a smarter kernel to exploit. Verdict: speculative decoding
cannot beat the 23.1 tok/s serial path on this engine and model. DSpark
stays shipped-but-off; a better drafter (DFlash2 class) is the only lever
left, and it is a drafter problem, not a kernel problem.

**Expert streaming shipped (Maya main, opt-in MAYA_MM3_POOL_GB).** The GLM
engine's ExpertPool now serves mm3: the routed experts stay in the GGUF
and page into a slot pool; the forward graph cuts at every router (route
segment writes carries, the host maps top-k ids to slots with ensure(),
the experts segment runs mul_mat_id on the pool tensors). Fixture parity
is identical to the all-resident path (rel L2 4.308e-05, greedy exact),
including under a 12-slot budget where eviction churns constantly. Live on
the XS pack with a 68 GiB budget: 73.2 GB pool of 83.7 GB experts, engine
RSS 76.9 GB against ~97 GB resident; warm decode 19.1 tok/s against 23.1
resident - the graph cuts and residual misses are the price, as expected:
this is a headroom mode, not a speed mode.

**256K attempt (pool 68 GiB + Q4 KV, 249,810-token prompt): FAILED.**
Prefill died at 146,944 tokens (~59%) after 1,921 s with a Metal
out-of-memory error - the same wall BF16 hit at 131K, just further out.
What still grows unchecked is the indexer key cache: it stays BF16 at
~61,440 B/token (~9 GB at 147K, ~15 GB at 250K) on top of the pool, the
Q4 KV and per-layer scoring transients. Proven ceilings today: 131K
context with the Q4 KV alone (125,010-token prefill completed, decode
10.76 tok/s); ~147K tokens reached with pool + Q4. Quantizing the
indexer key cache is the named next lever for 256K - not done.

**Strata registration landed** (local strata tree): the MiniMax family is
registered in setup.py (peasantsmith repo pinned at 0ac57407, SHA-256
tables for the Maya-XS and Maya-S sets), strata_control/minimax_sets.py
recognises a folder of the set by name and size, minimax_fit.py carries
the resident-vs-pool fit rules, and the models.py preview names the set
and states its Maya-engine status. The engine component itself
(strata-mm3, a transplant of the Maya engine above) is the remaining step.
## Addendum 2026-11-28 (night): all-quantized caches, 150K proven, indexer reuse

**Upstream v1.1.85 merged** into the fork's main (Inkling 2 Small
support, ik2 multi-GPU split, bench fixes; one conflict in
serve/models.py resolved by keeping both sides). Its multi-GPU is
several NVIDIA cards inside one Linux PC - there is no cross-machine
GPU tie-in. Fixture exact, 8/8 tests pass.

**The indexer key cache is Q4_0 now (Maya main fc6ca89a,
MAYA_MM3_IKC_Q4).** It was the last BF16 cache at ~61 KB/token and the
named wall in the 256K failure. At Q4_0 it costs ~15 KB/token: the
insert cpy quantizes, the scores mul_mat reads Q4_0 directly (queries
cast to F32 on that path - ggml-metal has no Q4_0 x BF16 mul_mat
pipeline). Fixture signature 1.198e-02 on the synthetic oracle -
block picks flip on random-weight score ties; the trained indexer's
scores have margins. Owner directive behind the change: no BF16
caches, quantized everything.

**150K context PROVEN** (the target replaced 256K): expert pool
68 GiB + Q4 KV + Q4 indexer cache, 148,410-token prompt - prefill
133.4 tok/s with no out-of-memory, decode 9.89 tok/s at 148K context.
The serve's resting posture is now the 65K config with both caches
quantized by default (20.44 tok/s short-context, text verified
coherent).

**Cross-layer indexer reuse shipped opt-in (Maya main e396d215,
MAYA_MM3_IKC_SHARE=N, default off).** Layers with il % N != 0 skip
their indexer scan and reuse the previous scoring layer's kept
blocks; the shared set lives inside the fused graph segment and is
reset at every commit and router cut, so it never crosses a segment
boundary (pool mode, which cuts every layer, never reuses in v1).
A/B at 53,510 tokens, resident, both caches Q4: share 2 gave prefill
243.1 vs 226.8 tok/s and decode 13.66 vs 12.74 tok/s - +7.2% on both.
Temperature-0 output drift is paraphrase-level: same facts, same
structure, different wording. Side observation: the quantized caches
also raised 53K prefill from the BF16 era's 176.7 to 226.8 tok/s -
the indexer scan was a prefill cost too, not only a decode one.

**On shrinking the 93 GB pack itself:** it is already IQ1_S
(~1.75 bits/weight). The only smaller formats are ternary (~1.6
bits, ~85 GB) applied on top of an already-quantized source - error
stacked on error - or expert pruning at a measured quality cost.
The clean route would need the ~856 GB full-precision source. With
the expert pool, the 93 GB is mostly a disk figure anyway (76.9 GB
resident at a 68 GiB pool budget), and decode reads active experts
only (~5.2 GB/token), so a smaller pack would not decode faster.
Verdict: the pack is as small as it usefully gets.

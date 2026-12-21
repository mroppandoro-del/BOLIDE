# BOLIDE Generation 26 (in progress): wide exact verification

Research branch. Goal: make a verification pass cost nearly the same whether it checks 1 token or 64, without changing a single output bit. That turns accepted draft tokens directly into throughput. This is the foundation for the 70B speed target.

## Why width matters (measured from Gen 25 logs)

Decomposing `gen25/results/spec3.jsonl` (70B IQ2_XXS, Quadro T1000 4 GiB, Xeon E-2286M):

| Step | Mean time |
|---|---:|
| Plain single-token step | 0.779 s |
| Depth-3 draft step, 1 token committed | 1.616 s |
| Depth-3 draft step, 4 tokens committed | 1.998 s |

Each extra committed token costs about 0.13 s of scalar replay. On top of that comes the batched bank pass and the draft. Gen 25 caps the bank at 7 columns. Its CPU path re-runs every token through the single-token graph, so at best the marginal cost per accepted token is about a third of a full step.

To reach tens of tokens per second, a token's marginal cost must fall far below that. Two things have to happen: (1) a pass must be cheap per extra column, and (2) the replay must go away. That means the batched pass itself has to produce results bit-identical to the single-token path.

## New: `wide.rs`, an exact multi-column IQ2_XXS kernel

* Decodes a tile of 4 weight rows once per 256-weight block and reuses it across every column. Each activation load feeds 4 rows.
* Activations are biased to unsigned (`a+128`) so the weight sign is applied once per row instead of once per column. A per-lane integer correction makes the lanes identical to the scalar `dot::<M>`. Float accumulation follows the same block order and horizontal reduction, so outputs are **bit-identical** to the verified single-token kernel at any width.
* Reproduces the `sign_epi8(-128, negative)` quirk of the stock kernel with an exact integer fixup. Real GGML q8_K activations never contain -128 (0 occurrences in 12.6M quantized values; the quantizer uses `iscale = -127/max`). The path is still covered by tests.

Tests: `python gen26/test_wide.py` checks 105,560 outputs on four real 70B tensors (q, k, ffn_up, ffn_down) at widths 1 to 64, including odd row counts and planted -128 values. All are bit-identical.

## Measured: one projection pass on real 70B matrices

`python gen26/bench_wide.py --threads 8 --rounds 5`. Layer 13, matrices preloaded in RAM, realistic activations (no -128), median of 5. Every timed output was checked bit-for-bit against the scalar reference. Raw data: `results/wide_bench_t8.jsonl`. The laptop's thermals move results by roughly ±25% between runs.

| ffn_down 8192x28672 | Scalar per token | Gen 25 short batch | Gen 26 wide |
|---|---:|---:|---:|
| 1 column | 5.5 ms | 5.3 ms | 6.6 ms |
| 7 columns | 39.4 ms | 17.3 ms | 15.4 ms |
| 32 columns | 133.8 ms | not exact | 42.1 ms |
| 64 columns | 281.4 ms | not exact | 82.9 ms |

ffn_up behaves the same: 64 columns in 80.4 ms versus 258.2 ms scalar, a 3.2x speedup. Above 7 columns, the installed backend's tiled batch path changes the reduction convention (Gen 25 `widths` failure). Gen 26 wide is the only exact option there. At 1 column, use the scalar kernel.

## Measured hardware envelope

* PCIe 3.0 x16 pinned host-to-device: **11.7 to 12.2 GB/s** (`cudaMemcpy`, 16 to 256 MiB).
* CPU wide kernel: about 1.0 to 1.3 ms per column per 60 MB IQ2 matrix with 8 threads. That's 0.9 to 1.3 G 32-weight group-ops/s per thread, about 3 cycles each against a 1-cycle port limit.

## New: exact GPU wide kernels (`wide.cu`)

The CUDA path follows the same exactness contract: lane k of each 256-value block sums `scale_j * dot4` over the 8 groups, then `fma(float(lane), dx*dy, acc)` runs in block order, followed by the AVX2 horizontal order `((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7))` and `*0.125`. It's compiled through NVRTC with `--fmad=false` and round-to-nearest intrinsics. Every configuration below matched the CPU scalar reference bit for bit on real 70B tensors.

| Kernel, VRAM-resident, ffn_up 28672x8192, 64 columns | Time | Per column |
|---|---:|---:|
| Gen 25 `columns<32,8>` | 96.3 ms | 1.50 ms |
| Gen 26 v1 tiled (decode in shared memory) | 30.7 ms | 0.48 ms |
| Gen 26 v3 product (`wide3_4_8_8`) after one decode pass | 11.8 ms | 0.18 ms |
| Gen 26 v3 decode, IQ2 to lane-major int8 (once per pass) | 4.4 ms | n/a |

Ablations (outputs deliberately wrong, timing only) showed v1 was limited by redundant weight decoding and staging, not arithmetic. v3 therefore decodes each weight once per pass in a coalesced kernel (13.7 GB/s of IQ2 input, faster than PCIe). A sync-free product kernel then uses only 128-bit loads and `dp4a`. v3 is now limited by L1 loads, not arithmetic. Raw data: `results/gpu_*.jsonl`.

## Measured: a full streamed layer pass

`python gen26/stream_layer.py`. All six IQ2_XXS matrices of layer 13 (218.4 MB) come from pinned host RAM, the way weights that don't fit in VRAM must. The GPU chunks them over PCIe, decodes and multiplies on two CUDA streams with double buffering. At the same time, the CPU wide kernel computes a share of every matrix's rows on 6 threads. All outputs of all six matrices were verified bit-identical. Medians of 3 passes, `results/stream_layer13*.jsonl`.

| Columns per pass | GPU only | Best CPU+GPU split | Per column |
|---:|---:|---:|---:|
| 8 | 33.1 ms | 23.9 ms (30% CPU) | 3.0 ms |
| 16 | 32.5 ms | 27.4 ms (20% CPU) | 1.7 ms |
| 32 | 43.0 ms | 35.0 ms (20% CPU) | 1.1 ms |
| 64 | 62.8 ms | 55.1 ms (10 to 20% CPU) | 0.86 ms |

The PCIe floor for this layer is 18.2 ms. With no CPU help, GPU decode plus product takes longer than the copy, so GPU compute is the current limit.

## What this implies (projection, not a measurement)

Scaling the measured layer pass to all 80 layers (17.5 GB of IQ2) gives about 2.2 s per 16-column pass, 2.8 s per 32 and 4.4 s per 64. That's 7, 11 and 15 tokens/s if every column were accepted. The projection excludes attention, the Q4_K `attn_v`, the 10 Q2_K `ffn_down` matrices, the Q5_K output head and VRAM-resident layers. For comparison, Gen 25 pays 0.78 s per single token, and each extra accepted token costs about 0.28 s. In the measured layer passes, the marginal cost of an extra column is about 35 to 50 ms model-wide. The 45 tokens/s target needs about 22 ms with high acceptance. The next walls: GPU product efficiency (about 3x from the int8 limit), fusing decode into the product, kernels for the remaining quant types, a batch-invariant attention so the wide pass replaces scalar replay, and acceptance length.

## New: BOLIDE's own exact 70B engine (`engine.py`)

BOLIDE now runs the Llama 3.3 70B forward pass itself. It is **bit-identical to stock llama.cpp** (llama-cpp-python 0.3.18, vendored in `.deps/ggufcpu`, llama.cpp `49bfdde`) in the reference configuration: CPU, f16 KV cache, no flash attention, no weight repacking (`use_extra_bufts=False`). Every op reproduces GGML's arithmetic:

* IQ2_XXS matmuls: Gen 26 wide kernels (CPU AVX2 and CUDA), verified against this GGML build's `vec_dot` and `mul_mat`.
* Q2_K, Q4_K, Q5_K matmuls and the q8_K activation quantizer: the stock GGML functions, called per row.
* RMS norm (sequential double sum), RoPE (MSVC `cosf`/`sinf`, iterative theta), residual adds: numpy with the same IEEE operations.
* Softmax and SwiGLU: Rust replicas of GGML's AVX2+FMA polynomial `expf`. The AVX2+FMA variant was identified by testing all three build variants against the DLL.
* Attention: Rust, `ggml_vec_dot_f16` order with n_kv padded the way llama.cpp pads it (256). Discovery: llamafile's sgemm only runs for 2 or more tokens ("only enable sgemm for prompt processing"). So stock llama.cpp attention rounds differently for prompt batches than for single-token decode; it is not batch-invariant. BOLIDE applies the decode arithmetic to every column, which makes it batch-invariant and keeps it equal to llama.cpp's decode.

`python gen26/test_ops.py` checks each op against the GGML DLL. `python gen26/test_engine.py` compares full 70B logits (128,256 per step) with `gen26/ref_llama.py`:

| Test (70B IQ2_XXS, "The capital of France is", 11 positions) | Result |
|---|---|
| Single-token decode, every step | bit-identical to stock llama.cpp |
| All 11 tokens in one wide pass | bit-identical to stock llama.cpp |
| Tree with a decoy sibling at every level | true path bit-identical |

## Measured: exact tree speculation end to end

`python gen26/spec.py --gpu 0.2`. The Llama 3.2 3B draft (stock llama.cpp, CPU) proposes a greedy chain with runner-up siblings. The engine verifies the whole tree in one pass and commits the longest path the 70B itself would choose. The output matched stock greedy decoding token for token in every run.

| Mode, 24 generated tokens | Tokens per pass | Decode t/s |
|---|---:|---:|
| Stock llama.cpp, CPU, one token per decode | 1 | 0.50 |
| BOLIDE engine, CPU only, tree depth 6 / width 2 | 5.2 | 0.52 |
| BOLIDE engine, GPU streaming, depth 6 / width 2 | 5.2 | 0.91 |
| BOLIDE engine, GPU streaming, depth 10 / width 2 | 6.75 | 0.81 |
| BOLIDE engine v2 pipeline*, depth 3 chain | 3.57 | 1.13 |
| **BOLIDE engine v2 pipeline*, depth 6 chain** | **5.2** | **1.29** |
| BOLIDE engine v2 pipeline*, depth 8 chain | 6.4 | 1.22 |

\* v2 pipeline: three CUDA streams (copy, decode, product); 1.8 GB of raw IQ2 resident in VRAM; a 40-slot raw ring prefetching up to 640 MB ahead; exact CUDA kernels for Q2_K, Q4_K and Q5_K (`kquant.cu`, bit-identical to GGML's AVX2 `vec_dot`), used for passes of 24 columns or more; a fused raw-IQ2 kernel (`wide4`) for passes of 4 columns or fewer; batched Rust attention and quantization. Pass time: 1.87 s at 2 nodes, 2.25 s at 4, 3.19 s at 8, 3.73 s at 13, 4.06 s at 16.

The prompt is repetitive, so acceptance here is high. Pass cost (GPU streaming, Rust attention): about 2.5 s for 2 nodes, 2.8 s for 8, 4.0 s for 16, 11 s for 64. The fixed cost is mostly the IQ2 stream: about 14 GB per pass over PCIe plus decode. The per-node cost is the GPU int8 product (about 80 ms per node model-wide) plus K-quant matmuls still on the CPU (about 40 ms). The T1000's integer throughput puts the GPU product's floor near 20 ms per node.

## Measured: varied prompts (honest benchmark)

`python gen26/bench_spec.py --ref` records stock llama.cpp greedy continuations, one token per decode: 32 tokens, raw prompts, CPU, same settings as above. `python gen26/bench_spec.py --depth 8 --gpu 0.27 --gpu-draft --threads 12` (3B draft; add `--draft PATH` for the 1B, below) regenerates them with BOLIDE exact tree speculation (v3 pipeline, below). **Every continuation matched the stock token IDs.**

| Prompt | Stock llama.cpp t/s | BOLIDE t/s (depth 8) | Tokens per pass | Speedup |
|---|---:|---:|---:|---:|
| Story ("Once upon a time…") | 0.543 | 2.734 | 4.12 | 5.04x |
| Code (Python docstring) | 0.558 | 4.774 | 7.20 | 8.56x |
| Explanation (photosynthesis) | 0.559 | 5.356 | 8.00 | 9.58x |
| Q&A ("Why is the sky blue?") | 0.568 | 4.877 | 7.40 | 8.59x |
| **Geometric mean** | 0.557 | **4.297** | | **7.71x** |

The table is the 4.297 run; with the residency change below the same command gives 4.333 (one more run: 4.310).

How the geometric mean moved (same prompts, same draft model, depth 8; every run token-identical to stock; `results/bench_spec_*.json`):

| Pipeline change | Geo mean t/s |
|---|---:|
| v2 pipeline (three streams, resident K-quants, v4 fused kernel) | 1.644 |
| + `wide5`: raw IQ2 rows staged through shared memory with coalesced loads (`wide.cu`) | 1.703 |
| + shared-input batching: q/k/v and gate/up quantize once, upload once and sync once | 1.864 |
| + VRAM residency moved to the last layers, and the next pass's first 640 MB prefetched behind the current pass | 1.869 |
| + **v3 pipeline**: GPU-resident forward with exact glue kernels, zero-copy small transfers, width-matched tiles | 2.405 |
| + GPU draft: the 3B draft runs from VRAM (31 ms per token instead of 108 ms on the CPU) | 3.439 |
| + occupancy-capped IQ2 tiles (`wide5L`, two CTAs per SM) and 12 CPU threads* | 3.596 |
| + fused K-quant kernels (`kfused`: Q2_K/Q4_K decoded from raw blocks in registers), norm squares staged in shared memory, CPU share 0.22 | 3.961 |
| + persistent Rust worker pool for the CPU rows (`share_run`, 16 threads, 32-row chunks from an atomic counter), wide exact Q5_K output kernel, CPU share 0.27 | 4.297 |
| + 200 MB more 70B weights resident in VRAM (smaller safety margin; about 70 MB stays free) | 4.333 |
| + Llama 3.2 1B Q4_K_M draft instead of the 3B (14 ms per token instead of 29; 1.1 GB more 70B weights resident) | 4.685 |
| + best-first draft trees (9 nodes chosen by path probability, `--budget 9 --ksib 3 --best`) and single-column draft kernels (12.0 ms per token) | 4.815 |
| + `wide6S` IQ2 kernel (sign masks by ALU, 12 to 14% faster), 12-node best-first trees, CPU share by pass width (`--budget 12 --wide-frac '{"11":0.24,"13":0.22,"15":0.19}'`) | 4.944 |
| + faster draft trees: nodes in their own KV slots (no cache re-sync), candidates from a GPU top-k kernel, q/k/v and gate/up in one launch each | 5.054 |
| + **`attn2`**: exact attention with K/V tiles staged once per KV head in shared memory (4.5 to 11x faster kernel) | **5.208** |

\* Measured from the console log; its result file was overwritten by a later run.

Pre-drafting the next chain on the GPU during verification (`--overlap`, a separate CUDA stream) hits on 1 to 2 of 5 passes for code, explanation and Q&A and never on the story, and slows verification by about 0.05 s: 4.373 against 4.310 in back-to-back runs, within run-to-run noise. With the worker pool, depth 10 ties depth 8 (4.294; code 5.70 t/s, story 2.46), and following the last pass's acceptance (depth = accepted + 3, 5 to 12) gives 3.796. Policy sweeps on the GPU-draft pipeline (before `kfused`), geometric mean t/s: fixed depth 12 3.204; adaptive depth from the observed acceptance rate (max 16) 3.547; depth 12 with confidence stop p=0.3 3.401, p=0.5 3.313; trees depth 6 width 2 2.886 (story improves to 5.5 tokens per pass, the rest lose depth), depth 8 width 2 on the first 2 or 4 levels 3.095 and 3.220. A plain depth-8 chain stays best. Earlier sweeps (v2 pipeline), geometric mean t/s: depth 4 1.305, depth 8 1.644, depth 12 1.563, depth 16 1.309; confidence-adaptive depth p=0.5 1.609, p=0.7 1.620. Pre-drafting the next chain on the CPU during verification did not help (v3: 2.414 vs 2.405). One run each on one laptop; thermal variance applies.

## New: v3 pipeline, a GPU-resident exact forward (`glue.cu`, `gpu_forward.py`)

The residual stream, the f16 KV cache and every per-layer op stay on the GPU. `glue.cu` reproduces the llama.cpp CPU decode arithmetic bit for bit: RMS norm with its sequential double sum, `quantize_row_q8_K`, RoPE (NORM mode, host-computed cos/sin from the same `ucrtbase` calls), single-token attention in `ggml_vec_dot_f16` order with the AVX2 `ggml_v_expf` polynomial and its 8-lane horizontal sums, SwiGLU and the residual adds. It compiles with `--fmad=false`, so FMAs appear only where GGML has them. `python gen26/test_glue.py` checks every kernel bit for bit against the CPU ops; `python gen26/test_engine.py all --gpu 0.2 --glue` checks whole 70B passes (single token, 11-wide, tree) against stock llama.cpp logits. All pass.

The CPU now only computes its row share of the IQ2 matmuls (`cpu_frac` 0.2, AVX2 wide kernel) and enqueues work. Two findings made this fast:

* **The copy engine serializes everything.** Small, latency-critical transfers (activations to the CPU, the CPU's rows back, per-pass metadata) queued behind up to 640 MB of weight copies, about 55 ms each time. They now go through GPU threads reading and writing mapped pinned host memory (`copy_bytes`, `merge_cols`), which never touch the copy engine. Pass time at 9 nodes fell from 2.24 s to 1.75 s.
* **Tiles must match the width.** Tree passes have 9 columns, but the fused IQ2 kernel's tile was 16 columns, so 44% of its work was on clamped duplicates. Width-matched tiles (`WIDE5(4, cols, 32, 2)`) and 2-row tiles for `ffn_down` (long K, few rows per chunk) took 9 nodes to 1.52 s.

| Verification pass | v2 pipeline | v3 pipeline | Streaming floor* |
|---|---:|---:|---:|
| 2 nodes | 1.70 s | 1.35 s | 1.26 s |
| 9 nodes | 2.48 s | 1.52 s | 1.47 s |
| 13 nodes | 2.77 s | 1.89 s | |

\* `floor_pass.py`: every GPU-share chunk issued back to back with no CPU share and no glue (16-column tiles). The copy engine moves 12.9 GB per pass at 11.6 GB/s.

## New: the draft on the GPU (`draft.cu`, `gpu_draft.py`)

The Llama 3.2 3B Q4_K_S draft (1.92 GB) now lives in VRAM, with the same `sync`/`tree` interface as the llama.cpp draft. Its matmuls use fused dequantize-and-dot kernels for Q4_K, Q5_K and Q6_K: a warp walks one row a block at a time, each lane takes 8 consecutive weights, two rows share each activation load (65 GB/s at one column). Attention, RoPE and the KV cache reuse the `glue.cu` kernels. The draft only proposes tokens, so it may round differently from llama.cpp. `python gen26/test_draft.py` shows the same 16-token greedy chains as the llama.cpp draft on three prompts, at 31 ms per token against 108 ms. The draft path also takes Q8_0 models and widths that are not multiples of 256 (`gemv_q80`). On SmolLM 135M Q8_0, `test_draft_q80.py` matches llama.cpp's 16-token greedy chains on two of three prompts; the third diverges at a near-tie (top-2 margin 0.0018). Any same-tokenizer Llama-3 draft in these formats can therefore replace the 3B with `--gpu-draft`. To make room, the 70B's VRAM residency shrinks to what is left (ring 32 slots, 2 decode slots), which costs about 0.07 s per pass. One 8-token draft now takes about 0.3 s instead of about 0.9 s.

## New: fused exact K-quant kernels (`kquant.cu` `kfused_*`)

With the draft in VRAM, the 70B's K-quant tensors (ten Q2_K `ffn_down`, eighty Q4_K `attn_v`) stream through the ring too. Their old path decoded each chunk into int8 planes and then reloaded them for every column through a 16-column tile: 367 ms of GPU time per pass for 1.15 GB. `kfused` decodes straight from raw blocks into registers, once per row block, and reuses them across a width-matched column tile. It uses the same integer lanes and float order, so it stays bit-exact (`python gen26/test_kfused.py`). At 9 columns, Q2_K takes 0.93 ms instead of 5.28 ms per 20 MB chunk, and Q4_K takes 0.18 ms instead of 0.94 ms per 4.7 MB matrix.

GPU time per 9-node pass, by kernel (`timeline.py --draftmode`): fused IQ2 903 ms, activation quantization 70 ms, K-quants 48 ms, CPU-row merge 23 ms, attention 17 ms. The copy engine is busy 1297 ms of a 1306 ms span, so **the pass is now bound by PCIe**: 14.6 GB at 11.3 GB/s.

| Verification pass (GPU-draft memory layout) | Before `kfused` | After |
|---|---:|---:|
| 2 nodes | | 1.28 s |
| 9 nodes | 1.49 s | 1.31 s (CPU share 0.22) |
| 13 nodes | 1.72 s | 1.54 s |

## New: a persistent CPU worker pool and a wide Q5_K output kernel (`wide.rs`)

Single-thread timing (`bench_cpu1.py`) shows the CPU IQ2 kernel costs about 140 cycles of decode per row block plus about 15 cycles per column, which is close to the `maddubs`/`madd` port limit. The loss was in threading. Equal Python jobs on 12 threads over 8 cores left hyperthread-paired cores finishing last, and every matmul group waited for them. `share_run` keeps 16 Rust workers alive and hands out 32-row chunks from an atomic counter, one call per group. One group (two 15 MB CPU shares) at 9 columns takes 4.19 ms instead of 6.5 ms (7.2 vs 4.6 GB/s); results are identical by construction. The 70B output projection (Q5_K, 722 MB, on the CPU) now uses `q5k_rows`, which decodes each row block once for all columns (bit-exact against stock `vec_dot`, `test_q5k.py`), and runs on the same pool. With the faster CPU side the best CPU share rises from 0.22 to 0.27. A 9-node pass takes 1.23 s, 11 nodes 1.30 s, 12 nodes 1.39 s.

Also tried: a CPU kernel on a pre-expanded 4-bit format of the CPU's rows (one `pshufb` per 32 weights, bit-exact, `iq2_to_nib` and `wide_nib_rows_v` in `wide.rs`). It is only 15% faster at 9 columns, because decode is not the main CPU cost, and it needs 7 GB of RAM, so it is not used.

## Measured: a 1B draft

`Llama-3.2-1B-Instruct-Q4_K_M.gguf` (0.81 GB, `bartowski/Llama-3.2-1B-Instruct-GGUF`) has exactly the same 128,256 tokens as the 3B and the 70B, and only Q4_K/Q6_K tensors, so the GPU draft runs it unchanged (`--draft PATH`). It drafts at 14 ms per token against 29 ms for the 3B. It frees about 1.1 GB of VRAM, which goes to 70B residency: a 9-node pass falls from about 1.22 to 1.16 s. Acceptance drops a little on story (3.67 vs 4.12 tokens per pass) and explanation (6.6 vs 8.0), and holds on code (7.2) and Q&A (7.4).

| Draft, depth 8, CPU share 0.27 | Story | Code | Explanation | Q&A | Geo mean |
|---|---:|---:|---:|---:|---:|
| Llama 3.2 3B Q4_K_S | 2.754 | 4.828 | 5.330 | 4.974 | 4.333 |
| Llama 3.2 1B Q4_K_M | 2.851 | 5.609 | 5.147 | 5.851 | **4.685** |
| Llama 3.2 1B Q8_0 (1.32 GB) | 1.885 | 5.484 | 5.895 | 5.585 | 4.295 |

The Q8_0 draft runs at 15.8 ms per token after `gemv_q80` was restructured (4 lanes per block, 2-byte loads; the first version took 37 ms). It accepts more on the explanation (8.0 tokens per pass) but far fewer on the story (2.54), and leaves less VRAM for the 70B, so Q4_K_M stays the default. All token-identical to stock. With the 1B Q4_K_M, depth 7 gives 4.007, depth 9 4.551, depth 10 4.204 and depth 12 4.068, because passes beyond 9 nodes push the CPU share up. CPU share 0.22/0.25/0.27/0.30 gives 1.191/1.154/1.136/1.131 s per 9-node pass, so 0.27 stays. Adding the runner-up as a sibling only where the draft's top-1 probability is below p (`--branch-p`, at most 3 siblings) gives 4.493 at p=0.5 (story acceptance rises from 3.67 to 4.12 tokens per pass, but the extra nodes cost as much) and 4.579 at p=0.3. Pre-drafting during verification (`--overlap`) with the 1B gives 4.539: it hits on 0 to 2 of 5 to 9 passes and slows each pass by about 0.05 s.

## Measured: the node budget, best-first trees and a faster draft

**What one more tree node costs.** Verify pass time against tree size (root included), 1B layout, CPU share 0.27, short context (`results` from the profiler runs; best of 3 to 4 passes):

| Nodes | 1 | 5 | 9 | 10 | 11 | 12 | 13 | 17 | 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pass (s) | 1.12 | 1.10 | 1.14 | 1.15 | 1.27 | 1.29 | 1.41 | 2.85 | 3.02 |

Up to about 9 nodes a pass is bandwidth-bound and extra nodes are almost free. From 10 nodes on, the CPU share becomes compute-bound (its time grows about 10% per column), and lowering the CPU share only moves the wait to the PCIe stream. At 17 nodes the IQ2 product needs a second column tile on the GPU. The usable node budget is therefore about 9 to 10 per pass.

**A replay simulator (`sim_tree.py`).** Because BOLIDE's output equals stock greedy decoding, the tokens a pass accepts from any draft tree are fixed by the stored reference continuation: the longest tree path that matches it. `sim_tree.py` runs only the GPU draft, replays a tree policy against the reference, and counts the exact passes and nodes; time is modelled from the pass table above plus the measured draft time. It ranks policies in minutes without running the 70B. Winners are then confirmed with `bench_spec.py`.

**A 128-token suite.** At 32 tokens one extra pass moves a prompt by about 20%, which can hide real differences. `bench_spec.py --ref --gen 128` stores separate 128-token stock references (`results/ref128_*.npz`, stock 0.585 to 0.595 t/s), and `--gen 128` benchmarks against them.

**Best-first trees (`GpuDraft.tree_best`, `--budget B --ksib K --best`).** The tree is grown one node at a time: the candidate token with the highest draft path probability (product of draft probabilities from the root) joins the tree, then the draft runs on it and offers its top-K children. Any node can grow a subtree, so the tree goes deep where the draft is confident and branches where it is not; the draft cache re-syncs to whichever branch it extends. `--budget B` without `--best` keeps the chain and adds leaf siblings only (`tree_budget`).

**Single-column draft kernels (`gemv_q4k_1`, `gemv_q6k_1`).** Draft decoding multiplies one column, but the draft GEMV kernels were laid out for up to 8 columns. The single-column versions (2 rows per warp, more warps in flight) take the 1B draft from 15.2 to 12.0 ms per token, with logits bit-identical to the 8-column kernels (`max |diff| = 0` on 30 tokens). The draft only proposes tokens, so this changes speed, not outputs.

| 1B Q4_K_M draft, CPU share 0.27 (all runs token-identical to stock) | Story | Code | Explanation | Q&A | Geo mean |
|---|---:|---:|---:|---:|---:|
| 32 tokens, chain depth 8 | 2.868 | 5.707 | 5.135 | 5.783 | 4.695 |
| 32 tokens, best-first 9 nodes, top-3 children | 3.036 | 5.802 | 6.066 | 5.029 | **4.815** |
| 128 tokens, chain depth 8, old draft kernels* | 3.308 | 4.166 | 4.356 | 3.559 | 3.823 |
| 128 tokens, chain depth 8 | 3.356 | 4.229 | 4.487 | 3.602 | 3.892 |
| 128 tokens, best-first 9 nodes, top-3 children | 3.463 | 4.498 | 4.228 | 3.681 | **3.946** |

\* From the console log; the result file was overwritten by the rerun with the new kernels. The 32-token chain row (4.695) is a rerun of the 4.685 configuration with the new draft kernels.

Best-first trees commit 8 to 13% more tokens per pass than the chain (128 tokens: story 5.00 vs 4.41, code 6.38 vs 5.54, Q&A 5.38 vs 4.78), but their 10-node passes cost about 0.08 s more, so the net gain is 2.6 to 3%. With 9 nodes in total (`--budget 8`) the simulator predicts only +0.6%. Longer generations run slower than the 32-token suite because acceptance is lower on later text and attention grows with context (a 9-node pass at about 150 tokens of context takes 1.20 s instead of 1.14).

**The CPU kernel and the clock.** Single-thread, the wide IQ2 kernel costs about 25 ns of decode per 256-weight row-block plus about 4.5 ns per column, the same with 32 cache-resident rows as with 1,024 streamed rows, so it is compute-bound, not memory-bound. A register-only AVX2 tile with the same three instructions per 32-weight product (`maddubs`, `madd`, `add`) runs only about 20% faster, so the kernel is close to what this core does with AVX2. Measured clocks: 3.58 GHz on one core and about 3.45 GHz on eight cores under AVX2 load, with the Windows power plan's processor boost mode set to "Efficient Enabled". The E-2286M is rated up to 5.0 GHz. Whether a more aggressive boost mode raises the sustained clock within the laptop's power limit has not been measured; changing it is a system setting left to the owner.

**Aligned activations for the CPU kernel.** A pure-register AVX2 test shows `vpmaddubsw` at 2 per cycle at the full 3.58 GHz, so there is no AVX clock penalty here. The same three-instruction product loop runs at 0.77 pairs per cycle on 32-byte-aligned data but only 0.50 when its loads straddle cache lines. The CPU kernel's activation blocks were 292 bytes (`q8_K`) with the int8 values at offset 4, so most of its 32-byte loads straddled lines. The `act` layout is now 320-byte blocks with the values at offset 32 (`wide.rs` `AS`/`QO`, written by `q8_rows` and by `Prepared`); the arithmetic is unchanged and `test_wide.py` passes (105,560 outputs bit-identical). The CPU share of a 10-node pass falls from 0.921 to 0.876 s and the pass from 1.188 to 1.153 s; the 32-token best-first benchmark measured 4.773, within run-to-run noise of 4.815.

**Draft-side ideas measured with the simulator (128 tokens, model t/s, best-first 9 nodes = 4.27):**

* Expanding several nodes per draft call. `GpuDraft.forward_nodes` runs tree nodes in one call with tree attention (each node attends to the prompt, its ancestors and itself; logits bit-identical to running each branch as a chain), and `tree_best_batched` grows the tree m nodes per call. With m = 3 a 9-node tree takes 76 ms instead of 139, but taking the top 3 candidates at once makes the tree too broad: tokens per pass fall from 6.1 to 3.4 (code) and the model drops to 2.84. The chain's sequential depth is what pays, so the draft's per-token time is the lever, not batching.
* A truncated draft head (score only token ids below N, `head_rows`): N = 100,256 leaves acceptance unchanged and saves about 4 ms per pass (4.29); N = 65,536 already loses acceptance (4.06), because token-id order is a poor frequency proxy.
* Temperature on the draft probabilities used for ranking: 0.8 gives 4.31, 1.3 gives 4.22, 1.8 gives 3.63; 1.0 stays (0.8 is within the noise of this suite).
* What if extra nodes were free (`sim_tree.py --flat 33`): best-first trees of 16 nodes would reach 4.98 (+16%) even with their longer sequential drafting (0.24 to 0.27 s per pass). That is the value of making the per-column IQ2 products cheaper on the CPU and the GPU.

## Measured: a faster exact GPU product and wider trees

**Where the GPU IQ2 kernel spends its time.** On one real 70B matrix (`blk.13.ffn_up`, 7,552 x 8,192), `wide5L` takes the same 0.83 ms at 1 and at 5 columns (about 19 GB/s of IQ2), roughly 4x more than its instruction count needs, so at low widths it is not instruction-bound. A register prefetch of the next shared-memory stage made it slower (register pressure), so VRAM latency is not the limit either. A timing-only variant without the two shared-memory table lookups per 32-weight group (grid entry and sign mask; wrong values) ran 23% faster at 9 columns and 17% faster at 16: 32 threads reading random entries of one table cause bank conflicts.

**`wide6S`: sign masks by ALU (`wide.cu`).** IQ2_XXS's sign table is `ksigns[b] = b | parity(b) << 7`, so the 4 sign bits a thread needs expand to byte masks with `((s4 * 0x00204081) & 0x01010101) * 0xFF`; only the grid entry still comes from shared memory. Integer lanes and float order are unchanged, the outputs are bit-identical (checked per matrix and by `test_engine.py all --draftmode`). Per matrix: 9 columns 1.06 to 0.91 ms (2-row tiles) and 0.99 to 0.88 ms (4-row tiles), 13 columns 1.30 to 1.13 ms, 16 columns 1.43 to 1.30 ms. It replaces `wide5L` in the engine (`GpuIQ2.iq2_kernel`). Also tried: one thread per full 8-byte grid entry (two lanes per thread, one 64-bit lookup and one decode for both, `wide7L`): exact, but equal at 9 columns and much slower at 16, where the doubled accumulators no longer fit in registers.

**A CPU share by pass width.** The faster GPU product can take more rows at larger widths, where the CPU share is compute-bound. Loading with a base share of 0.14 and choosing the share per pass (`eng.cpu_frac_for`, `bench_spec.py --wide-frac`): 13 nodes 1.39 to 1.27 s (share 0.22), 16 nodes 1.69 to 1.56 s (share 0.18); 9 nodes stay at about 1.13 s with 0.27.

| 1B Q4_K_M draft, all runs token-identical to stock | Story | Code | Explanation | Q&A | Geo mean |
|---|---:|---:|---:|---:|---:|
| 32 tokens, best-first 9 nodes (`wide6S`) | 3.076 | 5.681 | 5.974 | 5.158 | 4.817 |
| 32 tokens, best-first 12 nodes, CPU share by width | 2.654 | 5.839 | 6.260 | 6.159 | **4.944** |
| 128 tokens, best-first 9 nodes (`wide6S`) | 3.539 | 4.533 | 4.237 | 3.752 | 3.996 |
| 128 tokens, best-first 12 nodes, CPU share by width | 3.306 | 4.304 | 4.437 | 4.161 | **4.026** |

With 12 draft nodes Q&A commits 9.5 tokens per pass and explanation 9.25 (32 tokens); the story gains nothing from the extra nodes and loses to the longer passes (1.34 s). At 128 tokens a 13-node pass takes about 1.40 s, so the gain over 9 nodes shrinks to 0.8%. The 4.817 row is a rerun of the 4.815 configuration with the new kernel; its result file replaced the earlier one.

## Measured: where a pass spends its time

* **PCIe is the critical path.** `timeline.py` on a 9-node pass (1B layout, `wide6S`, CPU share 0.27): the copy stream is busy 1,092 ms of the 1,163 ms pass, moving 12.06 GB at 11.05 GB/s; GPU kernels are busy 881 ms (`wide6S` 704 ms, q8 70, `kfused` 48, merge 23, attention 18). Pass time is therefore (bytes that are neither resident nor on the CPU) / (PCIe + CPU throughput) plus about 0.07 s. Choosing which matrices are resident or which rows the CPU takes cannot change that total; only more VRAM for weights, faster PCIe or a faster CPU share can.
* **CPU memory traffic slows the copy engine.** Host-to-device copies reach 11.35 to 11.79 GB/s alone and 9.04 GB/s while 12 threads stream system RAM (`pcie_load` test; DDR4 at 2667 MT/s, the CPU's maximum, dual channel). In a pass the CPU share reads about 6 GB/s, and the copy engine averages 11.05 GB/s. A CPU weight format larger than IQ2_XXS (such as the 4-bit expansion above) would cost PCIe throughput.
* **The GPU runs at full clock** (1,455 MHz SM, 4,001 MHz memory, not throttled) during passes.
* **More VRAM headroom changes nothing measurable.** Free VRAM after a full cycle reads 0 MB; leaving 200 MB more unallocated gave the same 9-node pass time (1.137 vs 1.132 s), so nothing is being paged.
* **The draft's GEMVs stream at 81 to 90 GB/s back to back** (one matrix at a time: `ffn_gate` 86.9, output head 89.8 GB/s), against 67 GB/s for a whole draft token. The remaining 2.6 ms of each 12 ms token is the ~115 small kernels (norms, RoPE, attention, adds) and the gaps between kernels. A 32-values-per-lane single-column variant was slower (13.4 to 18.5 ms per token).
* **Value-sized trees** (`GpuDraft.tree_adaptive`, `bench_spec.py --adapt 2.0`: add the best candidate while its draft path probability times the worth of a token exceeds the measured pass-time step plus 12 ms of drafting) measured 4.937 against 4.905 for fixed 12-node trees in back-to-back runs, within noise. The story prompt stays at 4.12 tokens per pass with any tree shape.
* **GPU kernel variants:** replicating the grid table so each row of a warp reads its own banks gained 1 to 2% (not kept); a register prefetch of the next weight stage made `wide5L` slower.
* **Prompt lookup** (`GpuDraft.lookup` / `tree_lookup`: the tokens that followed the latest earlier occurrence of the text's last 2 to 8 tokens, merged into the best-first tree at no draft cost) changes nothing on these prompts (simulated 4.26 vs 4.27 with 3 extra nodes, 4.34 vs 4.36 at 12 nodes): where the text repeats, the 1B draft already predicts it.
* **CPU decode alternatives** (single thread, cycles per 256-weight row-block at 9 columns, nominal 4 GHz): current decode (four grid loads combined with shuffles, vector sign computation) 256 to 261; one `vpgatherqq` for the four grid entries 467 to 469, because gathers carry the Gather Data Sampling microcode mitigation on this CPU; signed weights from gen25's 256 KB `CODES` table (one scalar load per 8 weights, no sign work) 334 to 336, because the random table reads miss L1 and L2.

## Measured: faster draft trees

Building a 12-node best-first tree took 189 to 199 ms per pass, about 14% of a cycle. Three changes, none of which changes a proposed token:

* **Merged launches** (`GpuDraft.fused`): each layer's q, k (and v where it is also Q4_K) and its gate and up matrices are stored back to back in VRAM, so a single-column step multiplies each group in one launch. 12.1 to 11.7 ms per draft token; logits bit-identical (`max |diff| = 0` on 30 tokens).
* **No cache re-sync** (`GpuDraft.tree_fast`): `tree_best` re-ran the draft from the branch point whenever the next best node sat on another branch. Now every node is one single-column step in its own KV slot, attending to the prompt and its ancestors (`forward_nodes`), so switching branches costs nothing.
* **Candidates on the GPU** (`draft.cu` `topk_lse`): per node, one 1,024-thread block computes the log-sum-exp and the top-k logits (ties to the lowest id, as `np.argmax`), so 7 numbers come back instead of 128,256 logits followed by NumPy softmax and partition.

`tree_fast` builds the same trees as `tree_best` (checked on three prompts at 9 and 12 nodes) in 115 instead of 144 ms (9 nodes) and 150 instead of 192 ms (12 nodes). `bench_spec.py --best` uses it.

| 1B Q4_K_M draft, best-first 12 nodes, CPU share by width (token-identical to stock) | Story | Code | Explanation | Q&A | Geo mean |
|---|---:|---:|---:|---:|---:|
| 32 tokens | 2.731 | 5.853 | 6.407 | 6.369 | **5.054** |
| 128 tokens | 3.390 | 4.294 | 4.632 | 4.268 | **4.119** |

## Correction: how the headline numbers were counted

An audit of `bench_spec.py` found that the reported speeds flatter BOLIDE in three ways. The tables on this page keep the original metric so that rows stay comparable with each other; use the corrected numbers for any comparison with other software.

* **Overshoot.** `bolide_tps` divides all committed tokens by the wall time, and the last pass usually commits more than the requested length (33 to 38 tokens for a 32-token request). Only the requested tokens are checked against the reference. Counting only requested tokens, the 32-token result of 5.208 t/s is **4.70**, and the 128-token result of 4.488 is **4.40**. `bench_spec.py` now also reports `requested_tps`.
* **Stock baseline.** The stock timer includes a fixed start-up cost. From the difference between its 128- and 32-token runs, stock decodes at **0.607 t/s**, not 0.557. The corrected speedups are 7.7x (32 tokens) and 7.2x (128 tokens).
* **Best of three.** 5.208 was the best of three runs (5.069 to 5.208 in the original metric).

Two limits of the comparison: stock is CPU-only llama.cpp, one token at a time, without GPU offload or a draft model, so a tuned stock setup would be a stronger baseline and has not been measured; and prompt processing is excluded from BOLIDE's time (prompts are 9 to 21 tokens).

## Measured: exact attention with shared K/V tiles (`glue.cu` `attn2`)

At 150 tokens of context a 13-node pass took 1.50 s instead of 1.255 s, almost all of it waiting for attention before the output projection (about 3 ms per layer for a few tens of MFLOP). `attn` gives each (column, head) a warp whose lanes read whole K rows and strided V columns straight from VRAM: uncoalesced, and repeated for the 8 query heads that share a KV head and for every column.

`attn2` runs one CTA per (column, KV head), one warp per query head. Each 32-token tile of K rows and of transposed V is loaded once with coalesced loads into padded shared memory (row strides of an odd number of words, so the lanes' reads fall on distinct banks) and read by all heads of the group. Every product and every accumulation happens in the same order as in `attn` (the `ggml_vec_dot_f16` structure, the f16 rounding of q and of the probabilities, the double sum of the chunk sums), so outputs are bit-identical: checked against `attn` on random data with tree-shaped row lists (head dims 128 and 64, 1 to 13 columns, 7 to 480 tokens), by `test_glue.py` and by `test_engine.py all --draftmode`. Kernel time, 64 query / 8 KV heads: 13 columns at 160 tokens 3.56 to 0.33 ms, at 480 tokens 10.5 to 1.2 ms; 9 columns at 20 tokens 0.27 to 0.05 ms. The 1B draft (head dim 64) uses it too.

| 1B Q4_K_M draft, best-first 12 nodes, CPU share by width (token-identical to stock) | Story | Code | Explanation | Q&A | Geo mean |
|---|---:|---:|---:|---:|---:|
| 32 tokens | 2.808 | 5.975 | 6.518 | 6.728 | **5.208** |
| 128 tokens | 3.695 | 4.767 | 4.946 | 4.657 | **4.488** |

With `attn2` a 13-node pass at 128 tokens takes about 1.27 s instead of 1.40, and the 128-token suite gains 9% (4.119 to 4.488). Three 32-token runs gave 5.185 (draft still on `attn`), 5.069 and 5.208; the spread is the laptop's thermal variance.

## Measured: the cycle at 5.2 t/s

One cycle at the current best (12-node best-first tree, 13-node verify pass, CPU share 0.22 at that width), from `timeline.py` and the pass profiler:

| Part | Time | What bounds it |
|---|---:|---|
| Draft tree (1B on the GPU) | about 0.14 s | 12 sequential single-column draft steps, each about 11.7 ms (the draft's VRAM reads at 81 to 90 GB/s plus small kernels) |
| Verify pass | 1.23 to 1.29 s | PCIe copy stream busy 1,125 ms (12.87 GB at 11.44 GB/s) and GPU compute busy 1,156 ms (`wide6S` 979 ms) of 1,288 ms; the CPU share computes 22% of the IQ2 rows in about 0.82 s and waits about 0.2 s for activations |
| Output projection (end of the pass) | about 0.08 s | 722 MB of Q5_K on the CPU, 13 columns; the GPU and PCIe mostly idle |

Every resource is near its limit in its phase: PCIe and the GPU's integer throughput during the pass, the CPU share at its sustained clock, the draft at the GPU's memory bandwidth. Re-sweeping the CPU share after `attn2` left it unchanged (13 nodes: 0.22 and 0.24 both 1.23 s, 0.26 1.31 s; 10 nodes: 0.27 best at 1.14 s). Moving part of the output projection to the GPU would add its bytes to the PCIe stream or take VRAM from 70B weights, for an expected net gain under 2%, so it was not built. 15-node trees lose (5.208 to 4.672 on 32 tokens; passes of 1.6 to 1.75 s).

Further checks at this point: on the 128-token suite 11 draft nodes give 4.495, 12 give 4.488 and 13 give 4.387, so 11 to 12 is the optimum. A draft step replayed as a CUDA graph takes 10.39 ms against 10.98 ms launched normally (about 7 ms per 12-node tree), so the draft is bound by GPU time, not launch overhead, and graphs were not adopted. The two decode slots of the executor (about 88 MB each, used only by passes wider than 16 columns) are gone: every pass now runs the fused kernels, which tile any width in groups of 16 columns with the same arithmetic (a 40-column prefill is bit-identical to the same prompt in 8-column chunks), and the 0.17 GB goes to resident 70B weights (1.80 GB). Pass times moved within noise (9 nodes 1.124 s, 13 nodes 1.238 s). Projection, not a measurement: with the CPU share about 16% faster (an all-core clock near 4 GHz instead of the measured 3.45 GHz), the balanced share would rise from 0.27 to about 0.31 of the IQ2 rows, removing about 0.65 GB of PCIe traffic per pass, roughly 5% shorter cycles.

## Measured: a draft head on the 70B's own hidden states (pilot)

A draft that reads the 70B's state could agree with it more often than a separate 1B model, and could be far smaller. `GpuForward.capture` (off by default) exposes the normed final hidden states of a pass; `eagle_collect.py` runs the exact engine over local English text (installed packages' long descriptions) in 64-token chunks and stores per position the token, the 70B's greedy choice and the hidden state (fp16). It produces 8.2 tokens per second. `eagle_train.py` (CPU PyTorch) trains an EAGLE-style head: the next hidden state is predicted from the current one and the next token's embedding (projection to 1,024, a 2,048-wide MLP, residual), and scored through the 70B's own output rows for the 32,768 most frequent tokens of the training split.

Pilot, 12 documents (5,376 tokens) for training and 2 held out (896 positions), predicting the 70B's choice after the next token: the head reaches 26.6% top-1 at best and overfits after 3 epochs; the 1B draft scores 73.4% on the same positions (`eagle_oneb.py`). Heads of this kind are normally trained on millions of tokens; at 8.2 tokens per second a million exact training tokens would take about 34 hours on this laptop, so this route is bound by how fast the 70B can generate its own training data. The 1B draft stays.

## Measured: the remaining walls

* **PCIe is at its ceiling.** `bench_pcie.py`: pinned host to device through the copy engine gives 11.2 to 11.7 GB/s for 4 to 64 MB chunks, with one stream or two. GPU threads reading mapped host memory directly reach only 6.2 GB/s. Both at once drop to 7.8 GB/s.
* **The integrated GPU does not pay for itself.** `igpu.py` computes IQ2_XXS rows on the Intel UHD 630 through OpenCL. Every partial value of the lane contract is an integer below 2^24, so f32 FMAs reproduce it, and the results are bit-exact (`test_igpu.py`). It reaches only 0.13 to 0.27 GB/s at 9 columns, and it slows the CPU share 5 to 10% through the shared power budget, so it is not used.
* **Trees still lose on this pipeline.** At CPU share 0.27, depth 6 width 2 (13 nodes) gives 3.171 and depth 8 with siblings on the first 3 levels gives 3.976, against 4.33 for the depth-8 chain. Wider passes raise the CPU's column work.

* **The CPU's activations now come from the GPU in the CPU kernel's layout.** `q8_rows` also writes the biased block-major activations, copied down in one coalesced transfer, so the CPU no longer repacks them in numpy per matmul group. This is exact and cuts the CPU's critical path from 0.84 to 0.77 s per 9-node pass. End to end it measured 4.320, within noise of 4.333. Writing the layout straight into mapped host memory byte by byte was slower (1.31 s per pass), because each store became a separate PCIe write competing with the weight stream.
* **The GPU product kernel is near its instruction limit.** By instruction count, `wide5L` executes about one instruction per weight-column at 9 columns, about 45% of the T1000's peak, and TU117 has no tensor cores. Extra tree nodes therefore stay at roughly 0.04 to 0.1 s each.

* **The weights do not compress.** zlib and lzma leave an IQ2_XXS tensor at 100% of its size. The order-0 entropy of its fields (f16 scales, grid indices, sign and scale bits) is 96.7% of the raw size, so even ideal entropy coding would save at most about 3%, and the GPU would pay to decode it.
* **Per-matmul-type CPU shares** (`cpu_frac` as a dict, `--gpu '{"ffn_gate":0.30,"ffn_up":0.30,"ffn_down":0.34,"default":0.28}'`) balance each group's CPU and GPU time. A short sweep took a 9-node pass from 1.196 to 1.164 s, but in the full benchmark passes ran 1.23 to 1.27 s and the geometric mean was 4.274. Under sustained load the laptop's power limit lowers CPU clocks, and a larger CPU share loses the most. The default stays at 0.27.

A 9-node pass moves about 19 GB through two paths running near their measured limits: PCIe at about 11.4 GB/s and the CPU share at about 7 GB/s. That puts the pass near 1.2 s. With the 3B draft, a pass commits 4.1 (story) to 8.0 (explanation) tokens. The levers left are a draft that agrees with the 70B more often, which needs another model file, and fewer bytes per pass.

Envelope (projection from the measurements above, not a measurement). On this laptop a pass cannot drop much below about 1.05 s (19 GB over about 18 GB/s of combined PCIe and CPU throughput), and the usable node budget is about 9 to 10 nodes, so tokens per pass stays below 10. That bounds the current design here at roughly 7 to 8 t/s on the most predictable text. To reach 45 t/s, three walls have to move together:

1. **Bytes per accepted token.** Every pass streams about 16 GB that do not fit in the 4 GB of VRAM. Levers: more tokens per pass, more resident weights, a faster CPU share (clock, kernel).
2. **Compute per tree node.** Past about 10 nodes both the CPU and the GPU kernels are compute-bound, so wide trees cost real time. Levers: cheaper per-column IQ2 products on both sides, which would let one pass verify 16, 32 or more nodes for nearly the same time.
3. **Draft agreement.** Even a large tree only pays off if the draft predicts the 70B well. Levers: tree policies (best-first trees above), and better drafts.

A GPU that holds the whole 19.1 GB model removes wall 1 outright. On this machine the target means moving all three, by a lot: at the current pass time of about 1.25 s, 45 t/s needs about 56 accepted tokens per pass (today 4 to 9.5), with each verified column costing a fraction of today's 35 to 90 ms. No measured result here shows a path to that; the simulator puts free 16-node trees at only 16% more speed.

## Found: runtime fragility

Ollama self-updated on 2026-12-18 05:56. The pinned `libllama.dll` (ABI hash `4e3334dc...`) is gone and no copy exists on this machine, so the Gen 23 to 25 native and accelerated 70B paths refuse to start. The portable llama-cpp-python route is unaffected. Fix: build and vendor a pinned GGML/llama.cpp ourselves instead of borrowing Ollama's DLLs.

## Next

1. A 9-node pass is now balanced between PCIe (73% of IQ2 rows) and the CPU (27%, at about 7 GB/s with 16 threads). Both sides are near their measured limits; the next gains need fewer bytes per pass or more accepted tokens per pass.
2. Make extra tree nodes cheap: per-column cost of the IQ2 products on the CPU and the GPU sets the node budget, and with it the ceiling on tokens per pass.
3. Raise accepted tokens per pass: a better draft for low-acceptance text (the story prompt accepts 4.1 tokens per pass).
4. Own the runtime: a vendored, pinned GGML build.

Run the fastest measured setup on your own prompt (prints each pass, then tokens/s and whether the output matches the stored stock reference):

```
python gen26/spec.py --gpu-draft --gpu 0.27 --depth 8 --width 1 --gen 24 --prompt "The capital of France is"
```

On the default prompt this measured 4.19 t/s at 6.4 tokens per pass, token-identical to stock greedy decoding.

Build: `gen26/build.ps1` (Rust, `target-cpu=haswell`) gives `.deps/g26/wide.dll`. CUDA kernels compile at run time through NVRTC into `.deps/g26/*.cubin`. Tests: `python gen26/test_wide.py` (CPU), `python gen26/gpu_v3.py` (GPU, exact-checked), `python gen26/stream_layer.py` (streamed layer, exact-checked), `python gen26/test_glue.py` (glue kernels, exact-checked), `python gen26/test_engine.py all --gpu 0.2 --draftmode` (whole passes in the GPU-draft memory layout, exact-checked).

Reference logits (`results/ref_logits*.npz`, 5 to 15 MB) are not stored in the repository. Regenerate them with `python gen26/ref_llama.py` (add `--gen 24 --out gen26/results/ref_logits_long.npz` for the speculation check). The 70B tests expect the model at `.deps/70b/Llama-3.3-70B-Instruct-IQ2_XXS.gguf` and the draft at `~/Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf`. Pinned Python packages come from `.deps/ggufcpu` (llama-cpp-python 0.3.18). The CUDA runtime and NVRTC come from the Ollama installation, as in Generation 25.

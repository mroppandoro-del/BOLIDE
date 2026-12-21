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

`python gen26/bench_spec.py --ref` records stock llama.cpp greedy continuations, one token per decode: 32 tokens, raw prompts, CPU, same settings as above. `python gen26/bench_spec.py --depth 8` regenerates them with BOLIDE exact tree speculation (3B draft chain, GPU streaming). **Every continuation matched the stock token IDs.**

| Prompt | Stock llama.cpp t/s | BOLIDE t/s (depth 8) | Tokens per pass | Speedup |
|---|---:|---:|---:|---:|
| Story ("Once upon a time…") | 0.543 | 1.117 | 4.12 | 2.06x |
| Code (Python docstring) | 0.558 | 2.104 | 7.20 | 3.77x |
| Explanation (photosynthesis) | 0.559 | 2.365 | 8.00 | 4.23x |
| Q&A ("Why is the sky blue?") | 0.568 | 2.197 | 7.40 | 3.87x |
| **Geometric mean** | 0.557 | **1.869** | | **3.36x** |

How the geometric mean moved (same prompts, same draft, each run token-identical to stock; `results/bench_spec_*.json`):

| Pipeline change | Geo mean t/s |
|---|---:|
| v2 pipeline (three streams, resident K-quants, v4 fused kernel) | 1.644 |
| + `wide5`: raw IQ2 rows staged through shared memory with coalesced loads (`wide.cu`) | 1.703 |
| + shared-input batching: q/k/v and gate/up quantize once, upload once and sync once | 1.864 |
| + VRAM residency moved to the last layers, and the next pass's first 640 MB prefetched behind the current pass | 1.869 |

Depth sweep (v2 pipeline), geometric mean t/s: depth 4 1.305, depth 8 1.644, depth 12 1.563, depth 16 1.309. Confidence-adaptive depth up to 16 (stop when the draft's top-1 probability falls below p): p=0.5 1.609, p=0.7 1.620. One run each on one laptop; thermal variance applies.

### Measured: where a pass goes (`timeline.py`, CUDA events on every copy and kernel)

| Pass width | Wall | PCIe copy busy | GPU kernels busy | Copy rate while busy |
|---|---:|---:|---:|---:|
| 2 nodes | 1.70 s | 1.15 s | 1.10 s | 11.3 GB/s |
| 9 nodes | 2.48 s | 1.14 s | 1.48 s | 11.4 GB/s |

Before the residency change, every pass began with a 150 to 208 ms copy stall: the ring filled during the resident first layers and then waited. That stall is gone. Neither the copy engine nor the GPU is saturated: about 0.5 s (2 nodes) to 1.0 s (9 nodes) of each pass is CPU-side orchestration between matmuls (Python kernel launches 0.26 s, attention 0.12 s, norms, RoPE and activation quantization), during which the GPU waits. The next step is to move those per-layer ops onto the GPU with exact kernels (in progress), so a pass approaches max(copy, compute).

## Found: runtime fragility

Ollama self-updated on 2026-12-18 05:56. The pinned `libllama.dll` (ABI hash `4e3334dc...`) is gone and no copy exists on this machine, so the Gen 23 to 25 native and accelerated 70B paths refuse to start. The portable llama-cpp-python route is unaffected. Fix: build and vendor a pinned GGML/llama.cpp ourselves instead of borrowing Ollama's DLLs.

## Next

1. Done: batch-invariant exact engine and tree verification (above). Next: exact K-quant kernels on the GPU or as CPU wide kernels, to remove the 40 ms per node.
2. Close the GPU gap: fuse decode into the product, raise L1 reuse, and auto-tune tiles per width.
3. Own the runtime: a vendored, pinned GGML build.
4. Raise accepted tokens per pass: tree verification, self-drafting, n-gram lookup.

Build: `gen26/build.ps1` (Rust, `target-cpu=haswell`) gives `.deps/g26/wide.dll`. CUDA kernels compile at run time through NVRTC into `.deps/g26/*.cubin`. Tests: `python gen26/test_wide.py` (CPU), `python gen26/gpu_v3.py` (GPU, exact-checked), `python gen26/stream_layer.py` (streamed layer, exact-checked).

Reference logits (`results/ref_logits*.npz`, 5 to 15 MB) are not stored in the repository. Regenerate them with `python gen26/ref_llama.py` (add `--gen 24 --out gen26/results/ref_logits_long.npz` for the speculation check). The 70B tests expect the model at `.deps/70b/Llama-3.3-70B-Instruct-IQ2_XXS.gguf` and the draft at `~/Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf`. Pinned Python packages come from `.deps/ggufcpu` (llama-cpp-python 0.3.18). The CUDA runtime and NVRTC come from the Ollama installation, as in Generation 25.

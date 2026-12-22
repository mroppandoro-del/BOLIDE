# Gen 27 engine: exact decoding for ordinary models (Qwen2.5 7B, Llama 3.2 3B)

**Experimental.** State on one laptop (Xeon E-2286M, Quadro T1000 4 GB, Windows), Qwen2.5 7B Q4_K_M:

* `test_steps.py` steps 1 to 4 and 6 pass: 4,311 intermediate results are bit-identical to llama.cpp 49bfdde, and the CPU + GPU pass equals the CPU engine.
* With a 0.5B draft, 8 of 8 texts (128 tokens each) equal b13602's CPU tokens. Decoding ran at 14.5 tokens/s in a single run with other programs open.
  **There is no fair comparison with stock llama.cpp yet, so no speedup is claimed.**
* Llama 3.2 3B has not been run. `serve.py` (chat endpoint) is tested with a stand-in engine only.

## What "exact" refers to: the reference depends on the llama.cpp build

`scalar.py` and `ops.py` spell out every operation; `python test_steps.py 0` runs them against the CPU backends of both
builds in `.deps` on random data (no model, no GPU). Four operations give different bits in the two builds:

| Operation | 49bfdde, MSVC (`ref='old'`, Gen 26's reference) | b13602, clang (`ref='new'`, Gen 27's speed baseline) |
|---|---|---|
| Q6_K dot | offset 32 removed inside each integer lane | offset removed through the activation sums |
| Q5_K dot | min term: multiply, round, add | min term: one FMA |
| RoPE | both products rounded | second product rounded, first fused |
| Attention products | f16 x f16, query and probabilities rounded to f16 | f16 x f32 with FMAs, other reduction order |

Q4_K, Q8_0, Q4_0, the q8_K and q8_0 quantizers, RMS norm, softmax, SwiGLU, adds and embedding lookups agree. So Gen 26's
"bit-identical to llama.cpp" holds for 49bfdde (its 70B has a Q5_K head, and RoPE and attention in every layer); it does not carry
over to b13602 without the `new` variants. Every kernel here takes the reference as a compile-time or call-time flag.

In both builds the reference is one token per decode, `-fa off`, `--no-repack`, f16 KV cache. Prompt batches of two or more use
another attention kernel (llamafile), so stock is not batch-invariant in either build.

## Gen 26 assumptions and where they went

| Assumption in gen26 | For Qwen2.5 7B / Llama 3.2 3B | Handled in |
|---|---|---|
| `llama.*` metadata, one file | `qwen2.*`, two files | `model.py` (rejects unknown architectures and unused tensors) |
| RoPE on adjacent pairs | Qwen2 rotates pairs (i, i+64) | `ops.rope`, `rope_kv27` |
| no biases | Q, K and V biases in every layer | `rope_kv27` adds them before RoPE |
| head size = width / heads | stated separately in some files | `attention.key_length` |
| separate output matrix, on the CPU, Q5_K | 7B: Q6_K, 447 MB; 3B: tied to the Q6_K embedding | split between CPU and GPU like any matrix |
| quant types IQ2_XXS, Q2_K, Q4_K, Q5_K | Q6_K is 28.6% of the 7B's bytes | `kq.cu`, `kwide.rs` |
| `cpu_rows` = 0 for K-quants | the whole model is K-quants | CPU share for every type |
| vocabulary 128,256 in a buffer size | 152,064 | sized from the file |
| tensors longer than VRAM: 640 MB ring | nearly everything fits | small ring, only for what does not fit |
| 8 query heads per KV head | 7 (7B), 3 (3B) | `attn27` splits heads over blocks as shared memory allows |
| llama draft in K-quants, width a multiple of 256 | 0.5B: width 896, Q4_0 layers, Q8_0 head, 151,936 tokens | `qdraft.py`, `draft27.cu` |

Widths: exact GPU products existed for Q4_K at 1 to 16 columns, for Q5_K only through the slow decode path in 16-column tiles, for
Q6_K, Q8_0 and Q4_0 not at all; exact wide CPU rows only for IQ2_XXS and Q5_K. Q8_0/Q4_0 as *targets* (SmolLM2, 0.5B) are specified in
`scalar.py` but have no fast exact kernels yet.

## Design

* **Lane-major planes** (`planes.py`, `kq.cu`). An exact product has 8 integer lanes per block and lane k needs bytes 4k..4k+3 of four
  32-byte rows. Regrouped at load time, that is one 128-bit load instead of four narrow ones, and a column's scale and min sums
  come in one more instead of five. `kq_emul.py` executes the kernel's bit manipulation in NumPy: exact for all three types and both references.
* **CPU rows for K-quants** (`kwide.rs`). One decode per row block, up to 8 columns per tile, blocks grouped so activations stay in L1.
* **No streaming when CPU + VRAM hold the model.** With about a third of the FFN and output rows on the CPU nothing crosses PCIe.
* **Doorbells.** The 7B has 57 CPU/GPU meeting points in a pass of about 0.1 s, so launch and wake-up latency matter. The whole pass is
  enqueued once; both sides poll flags in mapped memory. If a flag is missed the pass is discarded and repeated with event syncs.
* **Trees sized by value** (`qdraft.tree_value`). A node joins while its draft path probability times the current seconds per token
  exceeds its measured cost. Code gets deep trees, stories one or two nodes.

## Time model (`python time_model.py`; estimates made before the first run)

The first run reached 14.5 tokens/s with the draft, not the 22 to 28 estimated here. The difference is not explained yet.

Inputs are marked measured or assumed in the file. Usable VRAM (3.6 GB), CPU ns per Q4_K block, DRAM share and handshake times are assumptions.

| Qwen2.5 7B, stock 6.06 t/s (measured) | 1 column | 5 | 9 | 13 | No draft | With 0.5B draft |
|---|---:|---:|---:|---:|---:|---:|
| Gen 26 kernel speed, event syncs | 85 ms* | 100* | 124* | 152* | 10.8 t/s | 22.5 t/s (3.7x) |
| IQ2-like kernel speed, doorbells | 76 ms | 81 | 106 | 141 | 13.2 t/s | 27.6 t/s (4.6x) |

\* pass times are printed with doorbells; event syncs add about 8 ms.

The draft column fits one acceptance rate per prompt to the measured llama.cpp runs (drafts of 4 and 8) and takes the best depth per
prompt, which is optimistic; the draft step (8 ms) is assumed. **Llama 3.2 3B: 0.75x to 1.0x of stock.** It fits in VRAM, where stock's GPU
float path has no handshakes and no q8_K quantization. The exact engine is for models that do not fit; it should not be used below that.

## Test order

`python test_steps.py N MODEL [...]`: 0 arithmetic; 1 Rust rows; 2 GPU products and their speed; 3 glue kernels; 4 CPU engine against every
llama.cpp intermediate; 5 batch invariance; 6 GPU engine against CPU engine; 7 tokens against b13602; 8 pass times. `build.ps1` builds the DLL,
`ref_dump.py` makes the reference files. Step 2 at 9 columns decides whether the speed plan holds: the 7B needs about 15 ps per weight
(Q4_K matrix of 18,944 x 3,584 in about 1.0 ms).

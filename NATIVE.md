# Native hybrid inference case study

Local inference experiments for memory-constrained GPUs. A Llama 3.3 70B Instruct IQ2_XXS GGUF ran on a **4 GiB Quadro T1000 plus 32 GiB system RAM**. The fastest tested general drafting configuration averaged **1.712 decode tokens/s**, up from **0.888** for the unmodified runner on four short prompts. All 128 generated token IDs and the per-prompt SHA-256 digests of the committed float32 logits matched.

This is a research prototype. The model is already quantized. Losslessness refers to the supplied file and the tested execution comparisons. The 19.10 GB file still needs host memory. The local 3B speed reference was 47.06 tokens/s.

## Reproduce the 70B run

The source was [bartowski Llama 3.3 70B Instruct IQ2_XXS](https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/tree/b6c5c9f176f3279204034e1d16d393105e95cb88). Its SHA-256 is b9625ef8daa030849fc3a5c81fb1660c2a9c2aa677011577478d0e93045723ca. The draft was Llama 3.2 3B Instruct Q4_K_S, SHA-256 0fbba6b2d3fb9d319e546e91f7f04c44ce8278f1c2a133ca6db1e76619256be1. Supply your own licensed local copies. Replace target.gguf and draft.gguf below.

The tested machine used a Xeon E-2286M, 12 target threads, 6 draft threads, 512 context, 64-token prompt batches and 11 GPU units including the output head. Start with about 3.8 GiB free VRAM and 23 GiB available RAM to reproduce placement. Check --plan before running. Other applications can reduce available memory and change placement or prevent loading.

**Status, December 2026:** this path does not start with current Ollama installations. Ollama's auto-update replaced the exact library build that the version checks require. The measurements below were made before that.

The native path expects the Ollama libraries in the per-user Windows installation. Exact binary hashes are in gen23/runtime.py and gen25/extension.py. The build needs Rust with the Windows GNU target, PowerShell, curl and tar. It fetches digest-checked [llama.cpp headers](https://github.com/ggml-org/llama.cpp/tree/aa16847d7/ggml) and local Zig 0.14.1. CUDA uses the installed runtime and NVRTC. Other Ollama versions may require the portable path. Avoid bypassing ABI checks.

    ./gen25/build_all.ps1
    python gen25/launch.py target.gguf --plan
    python gen25/certify.py target.gguf --batch --threads 12 --tokens 9 --cases short tiny seven eight explain code chat story
    python gen25/launch.py target.gguf --fast --interactive
    python gen25/launch.py target.gguf --iq batch --verify draft --draft draft.gguf --threads 12 --depth 3 --interactive

The regular launcher enables the Rust path only after local validation. Calibration checks prompt coverage, token IDs and logit digests, aggregate first-token time, decode time and total time. It requires at least 3% lower aggregate decode and total time. --iq off disables this extension. Explicit --iq batch and --verify are research overrides. Start with the regular launcher for smooth single-token output. Drafting can increase individual pauses and uses extra memory. The Chat70B shortcuts assume the development machine's filenames and locations.

## How it works

1. The planner reserves KV and runtime space, then keeps a suffix of the model on the GPU. Most weights remain mapped on the host.
2. Rust decodes IQ2 magnitudes and signs inside AVX2 dot products. CUDA can read a bounded prefix of rows from a second, read-only view while CPU workers compute the rest. The independent mapping avoids a failed whole-matrix transfer seen with partially registered source pointers.
3. The draft proposes up to three tokens in the measured run. BOLIDE saves eligible CPU projections during a short batched pass, discards speculative logits and rewinds the KV state. The scalar graph checks each projection input byte for byte at the representation consumed by that operation. A miss triggers recomputation. The GPU tail still runs one token at a time.
4. A separate indexed archive uses reversible plane transforms and range ANS. It can restore individual blocks. Restore the original GGUF or SafeTensors file before inference.

## Measured results

Four fresh raw continuations of 32 tokens each, greedy decoding, one run per mode. Pooled decode excludes the first token. Mean response includes prompt processing and drafting on warm models. Startup, user interface and detokenization are outside these timings. The scalar extension and draft shared a loaded process. The plain baseline ran separately. Thermal and background variation remain uncontrolled.

| 70B mode | Decode tokens/s | Mean response |
|---|---:|---:|
| Unmodified runner | 0.888 | 42.41 s |
| Accelerated scalar | 1.284 | 30.54 s |
| Accelerated with 3B draft | 1.712 | 24.50 s |

The drafted path achieved **1.93× decode throughput** and **42% shorter mean response time** versus the fresh control. It accepted 85 of 111 proposals. Its longest inter-token gap was 2.27 s versus 0.94 s for accelerated scalar. Relative to accelerated scalar, mapped weight payload requests including prefill fell 62.5%, from 527.27 to 197.72 GB. These counters exclude other traffic and do not measure the PCIe link. The extension itself adds mapped GPU reads compared with the plain runner.

In a separate eight-prompt calibration, peak working set was 19.41 GB plain and 23.50 GB cooperative. The latter includes a second file view and 4.06 GB of registered pages. Working set can count shared pages more than once. No reduction in total RAM or VRAM is claimed. The earlier 0.850 tokens/s historical baseline gives a 2.01× ratio. Use the fresh comparison above for publication.

Reproduce the main comparison on a matching machine with the following two commands. Capture stdout as separate UTF-8 JSON Lines files. The supplied report reads gen25/results/spec3.jsonl and controls32.jsonl.

    python gen25/fresh.py --model target.gguf --cases ref_code ref_open ref_reason ref_edit --tokens 32 --modes plain --mib 4096
    python gen25/speculate.py --model target.gguf --draft draft.gguf --cases code open reason edit --modes scalar draft --depth 3 --tokens 32

See gen25/results for raw logs. The widths failure is preserved. Unverified batch scoring changed a token at width eight. The layer trace first observed a difference at GPU layer 70. Direct registration, confidence scheduling and the optional INT8 MMA kernels remain experimental and are excluded from the headline. Hardware outside this PC and 14B or 32B inference remain unverified.


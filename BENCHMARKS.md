# Cross-model benchmark results

## Shared-document inference

Across four CPU models, shared-document sessions ran **1.67x faster** and follow-up answers ran **2.54x faster**. Decode throughput alone was essentially unchanged (0.997x). All 24 paired answers matched token IDs and float32 logit hashes.

| CPU model | Full session | Follow-up answer | Follow-up first token | Decode only |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 1.541x | 2.412x | 3.476x | 0.925x |
| Qwen2.5 0.5B | 1.754x | 2.690x | 4.241x | 1.068x |
| Llama 3.2 3B | 1.669x | 2.485x | 3.705x | 1.000x |
| Qwen2.5 7B | 1.724x | 2.596x | 3.778x | 1.000x |
| **Geometric mean** | 1.670x | 2.544x | 3.790x | 0.997x |


Each row compares the same model with and without BOLIDE's aligned prefix reuse on a Xeon E-2286M running Windows. All four used llama-cpp-python 0.3.18 on CPU, six threads, a 512-token context and 64-token batches. Each session asked three different questions about the same document and generated eight greedy tokens per answer. The first request starts with empty KV. The next two reuse 128 tokens when enabled.

The four sessions per model ran in fresh, reuse, reuse, fresh order after warmup. Each ratio divides the baseline time by the reuse time for the same requests. The aggregate is the geometric mean of four model ratios. Times exclude startup, tokenization and display. These short runs are sensitive to background load. They measure repeated-document use. Unrelated prompts receive no prefix benefit. The baseline has reuse switched off; llama.cpp's server reuses a shared prompt prefix by default, so these ratios are not a gain over it.

## Memory and storage

Earlier native CUDA tests on four GGUF models reduced short-request KV allocation by approximately half when the request fit a 256-token allocation within a 512-token context. Full versus compact KV allocations were 11.25 to 5.63 MiB, 56 to 28 MiB, 28 to 14 MiB and 160 to 80 MiB. The paired IDs and hashes matched. This measures KV buffers only. No overall RAM or VRAM reduction was established.

The independent archive benchmark covered five model artifacts, counting the two Qwen shards together. Total size fell from 26,122,536,232 to 24,892,990,531 bytes, a 4.71% reduction. Framed Zstandard level 3 used 25,871,878,446 bytes. Every restored SHA-256 matched. See README.md for each format. The SafeTensors result is a storage test and is excluded from the GGUF inference average.

## Reproduction

Run from the release root. The first command validates the supplied logs. The second reruns the suite with your own paths in the listed order. Save stdout as UTF-8 JSON Lines. On Windows PowerShell 5 avoid its default UTF-16 redirection.

    python gen25/overall.py
    python gen25/suite.py smol-q8.gguf draft16.gguf llama-3b.gguf qwen-7b-00001-of-00002.gguf

Raw inference data is in gen25/results/suite.jsonl. The files were SmolLM2 135M Q8_0, Qwen2.5 0.5B Instruct mixed Q4_0 and Q8_0, Llama 3.2 3B Instruct Q4_K_S and Qwen2.5 7B Instruct Q4_K_M. See gen25/results/codec_real.jsonl for archive records and gen24/results for KV evidence.

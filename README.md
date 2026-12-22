# BOLIDE

**Bandwidth-Optimized Lossless Inference & Decoding Engine**

BOLIDE runs local GGUF and SafeTensors models. It can reuse completed prompt batches across related GGUF requests, size the native KV cache for short requests and archive model files in independently recoverable blocks. A specialized Windows extension shares selected matrix operations between an AVX2 CPU and a CUDA GPU.

**Ask follow-up questions with less waiting.** Across four CPU models, BOLIDE completed three-question document sessions **1.67× faster**. Follow-up answers were **2.54× faster**, with **74% less time to the first token**. All 24 paired answers matched the baseline exactly. The baseline is the same runner with prompt reuse switched off; llama.cpp's own server also reuses a shared prompt prefix by default, so expect little or no gain over it.

[Install and chat](#install-and-chat-on-windows) · [Benchmark methods and raw data](BENCHMARKS.md) · [Native acceleration](NATIVE.md)

## Tested laptop

We tested BOLIDE on an **HP ZBook 15 G6 mobile workstation** running Windows 11 Pro for Workstations, with an Intel Xeon E-2286M (2.40 GHz base), 32 GiB of RAM and an NVIDIA Quadro T1000 **laptop GPU with 4 GiB of VRAM**. The CPU suite below used six threads and no GPU acceleration. The native experiments used the CPU and GPU together.

## What changed in practice

| CPU model | Without reuse | With BOLIDE reuse | Follow-up speedup |
|---|---:|---:|---:|
| SmolLM2 135M | 21.23 tokens/s | 51.22 tokens/s | 2.41× |
| Qwen2.5 0.5B | 10.45 tokens/s | 28.10 tokens/s | 2.69× |
| Llama 3.2 3B | 2.10 tokens/s | 5.22 tokens/s | 2.49× |
| Qwen2.5 7B | 0.87 tokens/s | 2.27 tokens/s | 2.60× |

These are **effective follow-up rates**, including the wait while the model processes the prompt. BOLIDE reused 128 tokens of the same document for each follow-up. Each rate divides 32 output tokens by the summed time for four eight-token replies, excluding startup, tokenization and display. Ratios use unrounded times. The headline figures use geometric means on one Windows Xeon E-2286M PC.

This helps when you ask several questions about the same text. Unrelated prompts have no shared prefix to reuse. Once generation began, CPU decode speed was essentially unchanged on average (0.997× baseline).

### Running a model larger than VRAM

A **19.10 GB Llama 3.3 70B Instruct IQ2_XXS** model ran on a machine with a **4 GiB Quadro T1000 and 32 GiB of system RAM**. The CPU and GPU shared the work. Both runners used host memory. The full model never had to fit in VRAM.

| Native 70B test | Unmodified runner | BOLIDE with speculative decoding |
|---|---:|---:|
| Decode throughput | 0.888 tokens/s | **1.712 tokens/s (+93%)** |
| Mean response time | 42.41 s | **24.50 s** |

**This path does not currently start:** it depends on a specific Ollama library build that Ollama's auto-update has since replaced. This separate [experimental setup](NATIVE.md) used a 3B draft model and four short prompts. It requires extra memory and a compatible native build. The standard Windows installer uses the CPU backend. The 70B run remained much slower than the separate 3B reference of 47.06 tokens/s.

### Memory, storage and exactness

- **About 50% less KV cache** on four native GGUF tests. For 70B, the cache fell from 160 to 80 MiB when a short request fit in 256 tokens instead of 512. This measures the attention cache alone. Total RAM and VRAM savings were not established.
- **1.23 GB saved on disk** across five model artifacts, from 26.12 to 24.89 GB (4.71%). Every restored file matched its original SHA-256. Restore archives before inference.
- **100% output match in the tested comparisons.** All 24 paired CPU answers and all 128 generated tokens in the native 70B comparison matched their respective baselines. The SHA-256 hashes of the recorded float32 logits also matched. These comparisons use the same supplied weights, including existing quantization. They cannot guarantee identical results for every prompt, device or sampling setting.

[Publishing checklist](PUBLISHING.md)

Hardware, format and architecture support depend on the installed backends. Measurements are from one Windows PC. Restore archives before inference.

## Generation 26 research: an exact 70B engine

Research branch in [gen26/](gen26/README.md); not yet part of the installer. BOLIDE now has its own Llama forward pass. It is **bit-identical to stock llama.cpp** (llama-cpp-python 0.3.18 CPU, f16 KV cache, no flash attention, no weight repacking): every logit of a Llama 3.3 70B IQ2_XXS run matched. It is also **batch-invariant**. A wide pass, or a tree of drafted tokens, returns exactly the logits that sequential single-token decoding would. Stock llama.cpp is not batch-invariant here: its attention uses a different summation order for prompt batches than for single-token decode.

That makes exact tree speculation possible. A 3B draft proposes tokens, and the 70B verifies a whole tree in one pass, with weights streamed from host RAM over PCIe. Exact CUDA kernels cover IQ2_XXS, Q2_K, Q4_K and Q5_K. On the tested laptop, a 24-token greedy continuation:

| 70B IQ2_XXS decoding, same prompt | Tokens/s | Output |
|---|---:|---|
| Stock llama.cpp, CPU | 0.50 | reference |
| BOLIDE exact tree speculation (depth-6 draft chain, CPU + GPU) | 1.29 | identical token IDs |

On four varied prompts (story, code, explanation, Q&A; 32 tokens each), BOLIDE averaged **4.70 tokens/s against 0.61 for stock CPU-only llama.cpp, 7.7x (geometric mean, best of three runs)** with a Llama 3.2 1B draft and 12-node best-first draft trees; on 128 tokens each it averaged **4.40 tokens/s, 7.2x**. These are decode speeds for the requested tokens; prompt processing is excluded. The 0.61 baseline uses no GPU. The unmodified CPU + GPU runner in the table above reached 0.888 tokens/s on different prompts, which would make the ratio about 5.3x; a GPU-assisted baseline with a current llama.cpp build has not been measured yet. Earlier versions of this page reported 5.21 tokens/s and 9.3x, which counted tokens committed past the requested length and a stock timing that included start-up cost. The current pipeline keeps the whole 70B forward on the GPU with exact kernels (the CPU computes about a quarter of the IQ2 rows) and runs the draft model from VRAM. Every continuation was token-identical to stock greedy decoding. See [gen26/README.md](gen26/README.md) for kernels, measurements, tests and limits.

## Install and chat on Windows

1. Install [64-bit Python 3.11](https://www.python.org/downloads/windows/) with Tcl/Tk and **Add Python to PATH** enabled. Check that `python --version` shows 3.11.
2. On GitHub select **Code → Download ZIP** and extract everything to a writable folder. Developers can also clone with `git clone https://github.com/mroppandoro-del/BOLIDE.git`.
3. Double-click **Install.cmd** once. It needs internet access to install a CPU build of llama-cpp-python and dependencies in a private .venv folder. Wait for “Ready”.
4. Double-click **Start-BOLIDE.cmd**. Choose **Open GGUF** and select your own local instruction-tuned .gguf file with a chat template. Start small, for example a 0.5B or 3B instruct model that fits your RAM. No weights are included.
5. Try “Draft a three-day study plan.” Press **Enter** to send or **Shift+Enter** for a new line. Follow up with “Turn that into a checklist.” The first reply includes model loading time. Each answer appears when complete.

**New chat** clears the transcript and unloads the model. **Stop** ends generation and discards model history while leaving the transcript visible. Copy anything you need before closing. The app keeps no chat log. The 2,048-token window includes up to 256 new tokens per response. Older turns can drop out. Use the CLI below for different limits.

**Open folder** requires the optional SafeTensors dependencies below and a compatible local model with tokenizer and chat template. For Linux or macOS, follow the manual installation below with Python 3.11 and Tk, then run `python desktop.py` in the activated environment. Desktop testing covered Windows x64 CPU GGUF only.

If the window fails to open, run `.venv\Scripts\python.exe desktop.py` from the extracted folder to see diagnostics. If the installer cannot find a wheel, check your Python version and platform or install a compatible backend manually.

## License

BOLIDE's original code is open source under the [Apache License 2.0](LICENSE). Third-party software and model weights retain their own licenses. Check each model's terms before use or redistribution.

## Everyday chat and writing in the terminal

After setup, drop a local instruction-tuned GGUF or a compatible model folder onto **Bolide-Chat.cmd** on Windows. It uses the project's .venv if available. On other systems run the following command from your activated environment.

    python gen25/launch.py model.gguf --chat --context 2048 --tokens 256

Try “Write a short invitation to a school science fair.” Then ask “Make it friendlier and add a title.” BOLIDE passes previous turns to the model. Type /new to start over or /exit to quit. Each message is one line. Replies may stop at the output limit. Increase --tokens for longer answers and leave room for the prompt and conversation inside --context.

Choose a small Instruct model for responsive chat. Model quality determines writing, reasoning and coding ability. Check facts and review generated code before running it. BOLIDE generates text. It does not automatically edit files or run generated programs.

History stays in the running session. Older turns drop in pairs when space runs out. The launcher does not save a chat database. Terminal scrollback, redirected output and operating system logs may persist. /new resets the conversation without securely erasing memory. Only load trusted local files. Initial dependency installation and model acquisition require separate setup.

Use Bolide.cmd for independent requests or Bolide-Fast.cmd for eligible calibrated acceleration. Shared-document benchmark results do not predict casual chat speed. The new chat mode was smoke-tested with Qwen2.5 0.5B on Windows using portable CPU and native CUDA. Multi-turn Transformers chat is unverified.

### Troubleshooting

- Missing template or role error? Choose a chat-tuned model with a compatible template. For plain text completion use --raw without --chat.
- Out of memory? Reduce context length, close unused applications or use a smaller GGUF. Use --plan to inspect placement.
- Missing llama_cpp? Activate the environment used during setup and install a compatible llama-cpp-python build. CPU mode works without the optional native extension.
- Unexpected output? Try /new and a more specific request. The model can still produce inaccurate answers.

## Manual installation and CLI examples

Use Python 3.11 in a clean environment. Run from the extracted release root.

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r gen25/requirements.txt

For portable GGUF install a llama-cpp-python build appropriate to your machine. The CPU build tested here was 0.3.18. For local SafeTensors install compatible torch, transformers and safetensors packages. On Unix activate with the shell command “source .venv/bin/activate”.

    python -m pip install llama-cpp-python==0.3.18
    python gen25/launch.py model.gguf --device cpu --plan
    python gen25/launch.py model.gguf "Name a planet." --device cpu --tokens 8
    python gen25/launch.py model.gguf --interactive
    python -m pip install torch transformers safetensors
    python gen25/launch.py ./local-model-folder --device auto --tokens 16

Use --raw for an unformatted continuation. A blank line ends interactive mode. Each prompt is independent. Standard numbered GGUF shards must stay together. On Windows drag a file or local model folder onto Bolide.cmd if the required Python packages are on PATH. Bolide-Fast.cmd also allows locally calibrated cooperative CUDA.

| Route | Scope |
|---|---|
| Portable GGUF | Architectures and devices supported by the installed llama-cpp-python build. CPU tested on Windows. |
| Local Transformers | SafeTensors with config and tokenizer. CPU tested. CUDA, MPS and XPU depend on PyTorch and have not been validated here. |
| Native GGUF | Specific Windows x64 Ollama library build, CUDA and supported Llama or Qwen2 metadata. Version checks are enforced. |
| Rust and cooperative CUDA | Native IQ2_XXS matrices, Haswell-class instruction set and compatible libraries. End-to-end acceleration tested on one 70B model and one PC. |

## Lossless storage

Actual temporary files, all metadata included, with per-frame byte checks and whole-file SHA-256 verification. The two Qwen shards are summed. Zstandard used level 3 with the same framing overhead. These savings apply to disk storage.

| Source | Original bytes | BOLIDE bytes | Saved |
|---|---:|---:|---:|
| SmolLM BF16 SafeTensors | 269060552 | 178421432 | 33.69% |
| SmolLM Q8 GGUF | 144811360 | 134285415 | 7.27% |
| Llama 3B Q4_K_S | 1928200640 | 1813812264 | 5.93% |
| Qwen 7B Q4_K_M | 4683073632 | 4410327827 | 5.82% |
| Llama 70B IQ2_XXS | 19097390048 | 18356143593 | 3.88% |

    ./gen25/codec/build.ps1
    python gen25/codec/archive.py measure target.gguf --zstd
    python gen25/codec/archive.py pack target.gguf target.b25
    python gen25/codec/archive.py verify target.b25
    python gen25/codec/archive.py restore target.b25 restored.gguf

Keep the original. Only process trusted files. Output paths must be new. The codec is independent of CUDA. For Linux use a Rust cdylib build of gen25/codec/frame.rs with edition 2021 and optimization, writing .deps/g25/libframe.so. This Linux build has not been tested.

## Evidence and tests

    python gen23/test_decode.py
    python gen24/test_bolide.py
    python gen25/test_gen25.py
    python gen25/codec/test_archive.py
    python gen25/overall.py

## Credits

BOLIDE uses the [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/aa16847d7) GGML interfaces and quantization conventions, the gguf Python package, Rust, CUDA and optional Transformers backends. The INT8 experiment follows [NVIDIA's PTX matrix fragment specification](https://docs.nvidia.com/cuda/archive/12.2.1/parallel-thread-execution/). No model weights, installed libraries or machine profiles are distributed. See PUBLISHING.md before publishing.

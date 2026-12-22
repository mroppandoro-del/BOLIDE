# BOLIDE Generation 27 (preview)

**Experimental, on a test branch. No speedup is claimed yet:** fair, interleaved comparisons with stock llama.cpp have not been made.

| Part | What it does | State |
|---|---|---|
| [`engine/`](engine/README.md) | Exact CPU + GPU engine for models a little larger than VRAM | Bit-identical to llama.cpp on Qwen2.5 7B, one laptop. NVIDIA and AVX2 only |
| [`tool/`](tool/README.md) | One command in front of any GGUF model: tunes llama.cpp, serves a chat API, races itself against stock | Unit tests; real models only on the hosted machines below |
| `ci/` | Tests on GitHub's hosted Linux, Windows and macOS machines, on x64 and arm64 | CPU only: those machines have no GPU |

The hosted tests check the engine's CPU rows bit for bit against the official llama.cpp release and time the tool against stock. Shared
machines are noisy, so a ratio is given only when every round agrees, and none of them is BOLIDE's speed on a PC with a GPU.

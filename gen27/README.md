# BOLIDE Generation 27 (preview)

**Experimental, on a test branch. No speedup is claimed yet:** fair, interleaved comparisons with stock llama.cpp have not been made.

| Part | What it does | State |
|---|---|---|
| [`engine/`](engine/README.md) | Exact CPU + GPU engine for models a little larger than VRAM | Bit-identical to llama.cpp on Qwen2.5 7B, one laptop. NVIDIA and AVX2 only |
| [`tool/`](tool/README.md) | One command in front of any GGUF model: tunes llama.cpp, serves a chat API, races itself against stock | Unit tests; a real 1B model on five kinds of hosted machine. Not yet measured with a GPU |
| `ci/` | Tests on GitHub's hosted Linux, Windows and macOS machines, on x64 and arm64 | CPU only: those machines have no GPU |

The hosted tests check the engine's CPU rows bit for bit against the official llama.cpp release and time the tool against stock. Shared
machines are noisy, so a ratio is given only when every round agrees, and none of them is BOLIDE's speed on a PC with a GPU.

## Hosted results, 2026-12-22

[Run 51085858548](https://github.com/mroppandoro-del/BOLIDE/actions/runs/51085858548), commit 418edb9, llama.cpp b13602, CPU only.

**Exact rows.** All 25,878 rows of the engine's Q4_K, Q5_K and Q6_K products equal llama.cpp's own `haswell` build on each machine: Linux on an Intel Xeon
6975P-C and Windows on an AMD EPYC 9V74. The AVX-512 builds llama.cpp picks on those CPUs give the same rows. There is no arm64 version of this code.

**Speed, Llama 3.2 1B Q4_K_M: no gain.** On all five machines the tool found nothing faster than stock and kept the stock settings.

| Machine | Stock tokens/s, middle of 24 | Tool's choice |
|---|---:|---|
| Linux x64, Xeon Platinum 8573C | 19.4 | stock |
| Windows x64, EPYC 9V45 | 44.3 | stock |
| Linux arm64, Neoverse-N2 | 46.1 | stock |
| Windows arm64, Cobalt 100 | 42.1 (unsteady) | stock |
| macOS arm64, M1, CPU only | 50.9 (unsteady) | stock |

The macOS unit tests did not run the first time, because GitHub had no machine free; they passed in the next run.

**Speed, Llama 3.2 3B Q4_K_S with the 1B available as a draft: no gain either** ([run 51090410915](https://github.com/mroppandoro-del/BOLIDE/actions/runs/51090410915),
commit 42848d8). The tool kept the stock settings on all four machines that ran: Linux x64 on an EPYC 9V74 (15.5 tokens/s), Windows x64 on a Xeon
8573C (9.5), Linux arm64 (21.2) and Windows arm64 (19.8). GitHub had no Mac free for this one.

A rerun that lists what was tried ([run 51095469783](https://github.com/mroppandoro-del/BOLIDE/actions/runs/51095469783), commit 1b49252, this time with
macOS) shows that the draft model ran and did not pay. Best of its four settings against stock, in quick single runs while tuning:

| Machine | Best draft setting | Other settings |
|---|---:|---|
| Linux x64, Xeon 8573C | 0.99x | all 1.00x |
| Windows x64, Xeon 8573C | 1.06x, not confirmed in the tool's final comparison | 0.86x to 0.95x |
| Linux arm64, Neoverse-N2 | 0.78x | 0.78x to 0.99x |
| Windows arm64, Cobalt 100 | 0.85x | 0.73x to 0.99x |
| macOS arm64, M1, CPU only | 0.76x | 0.84x to 1.01x |

These are noisy single runs: `fill`, which should change nothing without a GPU, still came out between 0.93x and 1.00x.

So far the tool has shown no speedup without a GPU.

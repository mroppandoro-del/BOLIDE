# BOLIDE tool

One command in front of any GGUF model. It measures a few ways to run the model with llama.cpp on this PC, keeps the
fastest, and serves an OpenAI-compatible API.

    python bolide.py MODEL.gguf                 tune once (about 5 minutes), then serve http://127.0.0.1:8080/v1
    python bolide.py run MODEL.gguf "question"
    python bolide.py chat MODEL.gguf
    python bolide.py compare MODEL.gguf         race stock llama.cpp against BOLIDE on your PC
    python bolide.py tune MODEL.gguf            measure again
    python bolide.py info MODEL.gguf            show the settings it would try; loads nothing
    python test_tool.py                         tests, a few seconds, no model

Python (tested with 3.11) and `llama-server` (written for b13602). No packages. `--` passes further options to llama-server.
Profiles and logs go to `%LOCALAPPDATA%/bolide` (or `BOLIDE_CACHE`).

**Status: experimental.** On GitHub's hosted Linux, Windows and macOS machines (CPU only) it tuned and served Llama 3.2 1B and kept the stock
settings, because nothing was faster. It has not been measured on a PC with a GPU yet. Most parts are tested against a simulated machine and a fake
llama-server.

## How it works

| File | Job |
|---|---|
| `gguf.py` | Reads headers: architecture, layers, tensor sizes, KV size, tokenizer. Split files too. |
| `hardware.py` | Cores, RAM, and VRAM from nvidia-smi. |
| `plan.py` | Finds drafts and lists settings. Recognises trained draft heads (MTP, EAGLE-3) and checks that they belong to the model. A draft must pass the checks llama.cpp makes: same tokenizer kind, BOS/EOS, vocabulary within 128 entries, identical token text from id 5. Names are ignored. |
| `tune.py` | Starts servers and searches. |
| `control.py` | Decides during an answer whether drafting pays. |
| `proxy.py` | The API endpoint. Local connections only. |
| `compare.py` | The race against stock. |
| `exact.py` | Starts the exact engine's server. |

**Search.** Placement first (stock; fill VRAM; fill with small batches; more layers than `--fit` dares; dense FFN on the CPU;
MoE cache with three CPU shares), then speculation on the best placement (copying from the context, up to two drafts with three length limits),
then threads. In the last round the two leaders and stock take turns on four prompts with fresh timings. The winner must
beat stock by 2% after subtracting 1.64 standard errors; otherwise stock is kept. That makes "never slower than stock"
very likely, not certain: in 80 simulated searches with 8% timing noise and candidates 1% faster to 6% slower than stock,
5 picks were slower than stock, by 2.4% at most.

**VRAM.** `--fit` uses the free memory CUDA reports. With `-fitt 128` the 7B still left 847 MiB unused by nvidia-smi's count
(`results/q7_fit128.json`: 3249 of 4096 MiB). The tool tries up to six more layers, keeps 200 MiB free, and lets the timing decide,
because Windows pages instead of failing. Such a fixed split is used later only if as much VRAM is free as when it was measured;
otherwise the self-adjusting `-fitt 128` setting starts.

**Drafting per request.** b13602 ignores all speculative fields in the request body: the parser is compiled out
(`server-schema.cpp`, `#if 0`), and the slot would not read the values anyway (`server-context.cpp`, `get_n_draft_max`).
What remains is that a draft is never longer than the tokens still allowed minus one, so a request for two tokens does not draft.
The proxy asks for 16 tokens, compares the cost of the steps with the cost of not drafting, and then either streams the rest
in one request or continues in two-token requests from the server's cache, looking again after 32, 128, ... tokens.
Costs are measured while tuning; the decision uses accepted-token counts, so a busy PC does not disturb it.

Requests with tools, stop strings, a fixed seed, images or JSON schemas, sliding-window or recurrent models, and
models whose template mentions thinking, pass through unchanged. If drafting keeps losing on those, the tool restarts the server with the best setting without a draft.

**Compare.** `compare` starts stock llama-server (`-c 4096 -np 1`, everything else at its default) and BOLIDE in turn, swapping the order
every round, and asks both the same questions through the chat API. Speed is the whole answer's tokens divided by the time from sending the
question to the last word. A side is called faster only if every round agrees by at least 2%. `--out FILE` saves hardware, settings and
numbers, without paths or answers; nothing is sent anywhere. When BOLIDE keeps the standard settings for a model, it says so instead of racing.

**Exact engine (experimental).** `--exact` uses `../engine` instead of tuned llama.cpp, for Qwen2.5 and Llama 3 models in K-quants on an NVIDIA GPU; it needs
NumPy and the compiled `kwide.dll`. `compare --exact` races it against stock. Requests it cannot honour (tools, stop strings, penalties) are refused, not ignored.
The connection is tested with a stand-in engine only (`python ../engine/test_serve.py`). "Same text" can still say no: stock's own text changes with its layer
split, while this engine reproduces llama.cpp's one-token CPU decode.

## Exactness

Weights and sampling rules are not changed, and no setting that approximates (KV quantisation, for example) is ever tried.
But llama.cpp's CPU and CUDA kernels and its batch sizes round differently, so token-identical output is **not** guaranteed:
in Gen 27, moving layers changed 3 of 8 answers and drafting 5 to 7 of 8. The tool prints how many tuning answers match stock.

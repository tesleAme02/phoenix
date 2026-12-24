# phoenix

Runs a 30-billion-parameter mixture-of-experts model in under 2.8 GB of memory, on the CPU.
The dense weights stay in memory and the experts come from the disk as each token needs them,
through a cache that computes what it holds while it reads what it lacks, and what comes next.
When it repeats a passage, as in an edit of code, it checks many tokens in one step.

It is on its way to be all of [colibri](https://github.com/JustVugg/colibri) in Rust: see the
[roadmap](docs/roadmap.md). It runs on the CPU and needs neither colibri nor Python.

| Models | GGUF architecture | |
|---|---|---|
| Qwen3-Coder, Qwen3 with experts | `qwen3moe` | used and measured |
| Qwen3 | `qwen3` | used: Qwen3-0.6B |
| Qwen3.5 and Qwen3.6 | `qwen35` | used: Qwen3.5-0.8B; text only |
| Qwen3.5 and Qwen3.6 with experts | `qwen35moe` | used and measured: Qwen3.6-35B-A3B; text only |
| Gemma 4 | `gemma4` | used and measured: gemma-4-E4B-it, in 3.8 GB; text only |

Only the experts come from the disk, and the embedding when a model has an output of its own, as
Gemma 4's embedding of each token for every layer: a token reads its row. All the rest stays in
memory, in models without experts too.

## Use

```sh
cargo build --release

# once: pack the GGUF so that each expert is one read. The GGUF is not needed afterwards.
phoenix import Qwen3-Coder-30B-A3B-Instruct-Q2_K.gguf model

phoenix doctor model        # can this machine run it, and how well
phoenix chat model          # talk with it
phoenix serve model         # http://127.0.0.1:8000/v1
```

`phoenix help` lists the options. `--ram 2.8` sets the memory for the whole program, in GB; without
it, phoenix uses what is free. The model is a GGUF, in one file or in parts, with weights in any of
ggml's formats from 1 to 8 bits (`Q`, `IQ`, `TQ`, `MXFP4`, `NVFP4`) or in floats.

| | |
|---|---|
| macOS, ARM | what it is developed and measured on |
| Linux, ARM | the tests pass; the 30B model ran in a 3.8 GB virtual machine |
| Linux, x86 with AVX2 | the tests pass; nobody has run a real model yet |
| Windows, x86 with AVX2 | the tests pass; nobody has run a real model yet |

x86 processors need AVX2 and FMA (Intel since 2013, AMD since 2015). For older ones, build with
`RUSTFLAGS="-Ctarget-cpu=x86-64-v2"`: it works, many times slower.

### The server

| Path | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's, with tools and streaming |
| `POST /v1/completions` | text as it is |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic's, with tools and streaming |
| `GET /v1/models`, `/health` | |

It answers one request at a time, eight more wait, and it keeps the last conversation, so that its
next turn reads only what is new. Models that think do it when `enable_thinking`, `reasoning_effort` or
Anthropic's `thinking` asks for it, and it comes apart from the answer. `response_format` is accepted and not enforced. Images, log
probabilities and token penalties get an error that says so.

It listens to this machine only. `--host 0.0.0.0` opens it to the network; add `--api-key`.

### Behind colibri's server

colibri can still run phoenix as its engine: `COLI_ENGINE=target/release/phoenix c/coli serve
--model model`.

## Speed

Measurements, method and limits: [docs/benchmark.md](docs/benchmark.md).

## Develop

`cargo test` needs no model. `tools/make_fixture.py`, `tools/make_golden.sh`,
`tools/make_chat_golden.py` and `tools/make_families.py` rebuild, from a colibri checkout, the test models, the C engine's scores
and the server's prompts and tool calls that the tests compare with; `tests/families/gemma4.py`, from
llama.cpp, a tiny Gemma 4 and what llama.cpp gives for it and for gemma-4-E4B-it. `tools/linux.sh` runs the tests on
Linux in Docker, for ARM or x86. `cargo bench --bench kernels`
and `cargo bench --bench disk -- <directory>` measure the parts.

Apache-2.0. See [NOTICE](NOTICE).

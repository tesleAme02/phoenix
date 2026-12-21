# phoenix

Runs a 30-billion-parameter mixture-of-experts model in under 2.8 GB of memory, on the CPU.
The dense weights stay in memory and the experts come from the disk as each token needs them,
through a cache that computes what it holds while it reads what it lacks, and what comes next.
When it repeats a passage, as in an edit of code, it checks many tokens in one step.

It is on its way to be all of [colibri](https://github.com/JustVugg/colibri) in Rust: see the
[roadmap](docs/roadmap.md). Today it runs one family, Qwen3-Coder and the other `qwen3moe` models,
on the CPU, and needs neither colibri nor Python.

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
| Linux, ARM and x86 with AVX2 | the tests pass; x86 only under emulation, so its speed is not known |
| Windows, x86 with AVX2 | it compiles; nobody has run it yet |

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
next turn reads only what is new. `response_format` is accepted and not enforced. Images, log
probabilities and token penalties get an error that says so.

It listens to this machine only. `--host 0.0.0.0` opens it to the network; add `--api-key`.

### Behind colibri's server

colibri can still run phoenix as its engine: `COLI_ENGINE=target/release/phoenix c/coli serve
--model model`.

## Speed

Measurements, method and limits: [docs/benchmark.md](docs/benchmark.md).

## Develop

`cargo test` needs no model. `tools/make_fixture.py`, `tools/make_golden.sh` and
`tools/make_chat_golden.py` rebuild, from a colibri checkout, the test model, the C engine's scores
and the server's prompts and tool calls that the tests compare with. `tools/linux.sh` runs the tests on
Linux in Docker, for ARM or x86. `cargo bench --bench kernels`
and `cargo bench --bench disk -- <directory>` measure the parts.

Apache-2.0. See [NOTICE](NOTICE).

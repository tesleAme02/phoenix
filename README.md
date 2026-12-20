# colibri-rs

Runs a 30-billion-parameter mixture-of-experts model in under 2.8 GB of memory, on the CPU.
The dense weights stay in memory and the experts come from the disk as each token needs them,
through a cache that computes what it holds while it reads what it lacks, and what comes next.
When it repeats a passage, as in an edit of code, it checks many tokens in one step.

It is a companion to [colibri](https://github.com/JustVugg/colibri) and reads the model files
that colibri imports. `coli serve` and `coli chat` run it in place of their own engine.

## Use

```sh
# in a colibri checkout: pack the experts, one read each
c/coli import Qwen3-Coder-30B-A3B-Instruct-Q2_K.gguf <directory> --mode copy

cargo build --release

# chat, or an OpenAI-compatible server on port 8000, from the colibri checkout
COLI_ENGINE=<this checkout>/target/release/colibri-rs RAM_GB=2.8 c/coli chat --model <directory> --ctx 4096
COLI_ENGINE=<this checkout>/target/release/colibri-rs RAM_GB=2.8 c/coli serve --model <directory> --ctx 4096

# or one prompt, with its speed
target/release/colibri-rs <directory> --prompt prompt.txt --tokens 200 --ram 2.8
```

The memory is for the whole engine, and colibri's server takes up to 80 MB more. Without a limit it
uses what is free, and leaves the system 1.2 GB. coli's own `--ram` takes whole gigabytes only.
`--prompt` sends the file as it is, so write the model's chat marks in it.

Served, it answers one request at a time and keeps the last conversation, so its next turn reads
only what is new. `--cap` has no effect. Log probabilities (and `/v1/systemone`, which needs them),
grammars and images get an error, and a `seed` is ignored.

It runs `qwen3moe` GGUFs whose weights are Q2_K to Q6_K, on macOS and Linux. Only ARM has fast
kernels: on x86 it works through slow portable code.

## Speed

Measurements, method and limits: [docs/benchmark.md](docs/benchmark.md).

## Develop

`cargo test` needs no model. `tools/make_fixture.py` and `tools/make_golden.sh` rebuild the test
model and the C engine's reference scores from a colibri checkout. `cargo bench --bench kernels`
and `cargo bench --bench disk -- <directory>` measure the parts.

Apache-2.0. See [NOTICE](NOTICE).

# colibri-rs

Runs a 30-billion-parameter mixture-of-experts model in under 2.8 GB of memory, on the CPU.
The dense weights stay in memory and the experts come from the disk as each token needs them,
through a cache that computes what it holds while it reads what it lacks.

It is a companion to [colibri](https://github.com/JustVugg/colibri) and reads the model files
that colibri imports. **Early days:** it continues a prompt from the command line. It does not
speak colibri's serving protocol yet.

## Use

```sh
# in a colibri checkout: pack the experts, one read each
c/coli import Qwen3-Coder-30B-A3B-Instruct-Q2_K.gguf <directory> --mode copy

cargo build --release
target/release/colibri-rs <directory> --prompt prompt.txt --tokens 200 --ram 2.8
```

`--ram` is for the whole process; without it, the machine's memory less 1.2 GB. The prompt is
sent as it is, so write the model's chat marks in it.

It runs `qwen3moe` GGUFs whose weights are Q2_K to Q6_K, on macOS and Linux. Only ARM has fast
kernels: on x86 it works through slow portable code.

## Speed

Measurements, method and limits: [docs/benchmark.md](docs/benchmark.md).

## Develop

`cargo test` needs no model. `tools/make_fixture.py` and `tools/make_golden.sh` rebuild the test
model and the C engine's reference scores from a colibri checkout. `cargo bench --bench kernels`
and `cargo bench --bench disk -- <directory>` measure the parts.

Apache-2.0. See [NOTICE](NOTICE).

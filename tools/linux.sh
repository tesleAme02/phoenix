#!/bin/sh
# Tests phoenix on Linux from another system: tools/linux.sh <aarch64|x86_64> [docker options]
# It builds a program that needs no libraries, so any small image will do ($IMAGE). Docker emulates
# the other processor, which checks its results and says nothing of its speed.
set -eu
cpu=$1; shift; t=$cpu-unknown-linux-musl; root=$(cd "$(dirname "$0")/.." && pwd)
export "CARGO_TARGET_$(echo "$t" | tr a-z- A-Z_)_LINKER=rust-lld"
cd "$root"
tests=$(cargo test --no-run --target "$t" 2>&1 | tee /dev/stderr | sed -n 's/.*Executable tests.*(\(.*\))$/\1/p')
docker run --rm "$@" -v "$root:$root:ro" -w "$root" --entrypoint sh "${IMAGE:-alpine}" -c '
    uname -a; for t in "$@"; do "$t" 2>&1 | grep -E "^test |panicked|test result" | grep -v " ok$" || true; done' sh $tests

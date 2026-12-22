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
    uname -a; out=$(mktemp); failed=0
    for t in "$@"; do
        "$t" > "$out" 2>&1; e=$?
        grep -E "^test |panicked|test result" "$out" | grep -v " ok$"
        # a crash stops the binary before its summary: its last lines say why
        [ $e = 0 ] || { grep -q "^test result" "$out" || tail -n 2 "$out"; echo "${t##*/} exited with $e"; failed=1; }
    done
    exit $failed' sh $tests

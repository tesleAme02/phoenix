#!/bin/sh
# The C engine's logits for tests/fixture: tools/make_golden.sh <colibri checkout>
# It exits with 1 because the tokens ref.json expects are filler; only its dump matters.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd); tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cc -O3 -w "$1/c/qwen36.c" -I"$1/c" -lm -o "$tmp/qwen36"
cp -R "$root/tests/fixture" "$tmp/m"
echo '{"prompt_ids":[3,11,29,7,41,19],"full_ids":[3,11,29,7,41,19,0,0,0,0,0,0,0,0]}' > "$tmp/ref.json"
(cd "$tmp" && SNAP="$tmp/m" DUMP="$tmp/out" COLI_TEMP=0 COLI_LOOKUP=0 ./qwen36 8 8 >"$tmp/log" 2>&1) || true
[ "$(wc -c < "$tmp/out")" -eq 16384 ] || { cat "$tmp/log"; exit 1; }
cp "$tmp/out" "$root/tests/golden/logits.bin"
git -C "$1" rev-parse HEAD > "$root/tests/golden/colibri-commit"

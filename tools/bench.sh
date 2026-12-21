#!/bin/sh
# Compares with the C engine: tools/bench.sh <C qwen36 binary> <model dir> <prompt> <tokens> <experts a layer> <RAM GB for the same>
# Three alternated runs, greedy, no drafts. Empty the file cache first where the C engine matters.
set -eu
c=$1 model=$2 prompt=$3 n=$4 slots=$5 ram=$6; here=$(cd "$(dirname "$0")/.." && pwd)
for i in 1 2 3; do
    echo "run $i, C:"
    SNAP=$model Q36_MAXT=4096 N_NEW=$n COLI_TEMP=0 COLI_LOOKUP=0 COLI_TIMERS=1 "$c" "$slots" 8 "$prompt" 2>&1 >/dev/null | grep -E 'step\(\) total|TTFT|PEAK'
    echo "run $i, Rust:"
    "$here/target/release/phoenix" run "$model" --prompt "$prompt" --tokens "$n" --ram "$ram" 2>&1 >/dev/null | grep -v '^$'
done

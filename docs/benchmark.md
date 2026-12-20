# Against colibri's C engine

2026-12-20. Mac M1 (4 fast cores, 8 GB), internal SSD, macOS. Qwen3-Coder-30B-A3B-Instruct Q2_K,
packed with `--mode copy`. Both engines: 18 experts a layer, 4 threads, greedy, no drafts, context
4096. Three alternated runs; all are shown and the gain is between medians. The file cache was
emptied before each run. C is colibri `dev` `ee60884e` with the Q3_K NEON patch, which had doubled
its speed.

| Prompt | Tokens | C, tok/s | Rust, tok/s | Gain |
|---|---|---|---|---|
| code | 96 | 3.03 3.15 3.15 | 6.98 6.83 6.73 | 2.2x |
| chat | 96 | 3.74 3.61 3.82 | 9.30 9.31 9.20 | 2.5x |
| translation | 96 | 3.54 3.54 3.40 | 7.78 7.90 7.82 | 2.2x |
| after 2291 tokens | 24 | 2.30 2.23 2.49 | 4.89 4.69 4.96 | 2.1x |

Reading the 2291-token prompt: C 194 193 192 s, Rust 59 57 56 s (40 tok/s), 3.4x.
Peak memory: C 2.47 GB, and 2.85 after the long prompt; Rust 2.35 and 2.48.

**Not a 4 GB machine.** The process stayed under its limit, but the system around it had 8 GB.
x86, other disks and other models were not measured.

## Same answers?

The chat and long-prompt texts are identical to C's. Fed the same tokens, the two engines chose
the same next token 190 times of 192; the other two were near ties. The last float bits differ, and
at a rounding tie the int8 activations turn that into a score difference of 0.1 to 0.3 rms, like
the one between the C engine and its own float reference (`GQ_EXACT=1`).

## Where a token goes (code prompt, 146 ms)

88 ms waiting for the disk (226 MB, 65.5 % of experts already in memory) and 58 ms computing.
The disk is now the larger part: reading ahead is the next thing to try.

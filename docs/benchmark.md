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

The system around the process had 8 GB; for less, see below. x86 and other disks were not measured.

## Again, with reading ahead

2026-12-21, the same Mac, in use: the browser was open and 4.7 GB were in swap. phoenix `1a68469`
with `--ram 2.8`, its defaults; C as above. Three alternated runs of 96 tokens, medians, and the
file cache was not emptied. The gains are fair, the speeds a little low: minutes later phoenix gave
9.7 tok/s (code) and 12.2 (chat), the same as the version before the new families.

| Prompt | C, tok/s | phoenix, tok/s | Gain |
|---|---|---|---|
| code | 2.6 | 8.0 | 3.0x |
| chat | 2.7 | 9.7 | 3.6x |
| translation | 3.1 | 9.3 | 3.0x |

After reading 2291 tokens (67 to 80 s): 7.3 to 8.0 tok/s. Peak memory: phoenix 2.76 GB, C 2.0 without
the long prompt. Qwen3-0.6B and Qwen3.5-0.8B, Q4_K_M: 94 and 74 tok/s, in 0.56 and 0.72 GB.

## In 4 GB

A Linux with 3.8 GB in all: Docker's virtual machine on that Mac, with a database running beside,
and the model on the machine's own disk. `--ram 2.8`.

| Prompt | Threads | Peak memory | Least left available | tok/s |
|---|---|---|---|---|
| chat, 48 tokens | 8 | 2.53 GB | 1005 MB | 4.5 |
| code, 48 tokens | 8 | 2.53 GB | 997 MB | 3.3 |
| 2291 tokens, then 32 | 4 | 2.58 GB | 942 MB | 3.3 |

Nothing was swapped out and nothing was killed. **The speeds are not those of a 4 GB machine**: the
disk was awaited 9 to 28 ms a token, but computing took over twice as long as on the Mac itself, and
the same run varied from 3.0 to 6.4 tok/s with 3 to 8 threads. The virtual machine is the likely
cause; that was not shown.

## Reading a long prompt

Reading is computing: the disk was awaited 0.2 s of 57, and 87 % of the time went to multiplying
quantized rows. The ARM kernel now unpacks two weight rows at a time, so each load of an
activation row serves both. 2026-12-21, the Mac at rest, `--ram 2.8`, alternated runs:

| Prompt | Before, s | After, s | Gain |
|---|---|---|---|
| 2291 tokens | 57.1 59.1 57.7 | 53.6 53.3 52.3 | 8 % |
| an edit, 416 tokens | 8.7 9.1 | 7.8 8.0 | 12 % |

The texts are the same. On the kernel alone (`cargo bench --bench kernels`, 32 rows): Q3_K 175 to
185 GMAC/s, Q4_K 185-194 to 210, Q6_K 178 to 187-191.

Attention took most of the rest: 16 % of the computing, and its softmax 5 % more. Now the eight
query heads that share keys go together, so each key and value is loaded once for all of them, and
the softmax finds its largest value and its sums in vectors. A token at a time the heads still go
by fours, which leaves the threads more to share. 2026-12-22, the Mac at rest, pairs run in both
orders (before, after, after, before), four of the long prompt and three of the edit:

| Prompt | Before, s | After, s | Gain |
|---|---|---|---|
| 2291 tokens | 50.8 52.6 52.3 52.0 | 51.2 50.7 49.6 49.5 | 3 % |
| an edit, 416 tokens | 7.75 7.63 7.73 | 7.49 7.49 7.94 | under 1 % |

The texts are the same, and so are the attention's output bits. Attention grows with the square of
the prompt and the rest only with its length, so longer prompts should gain more; not measured.

Then Q2_K and Q3_K, 61 and 37 % of this model's products, stopped making a float of each group's
sum. Their scales are small integers, so a code times its scale fits a byte (Q3_K's with the sign
turned), and with the activations rounded again in blocks of 256, as llama.cpp rounds them for its
K kinds, the sum of a block of 256 is an exact integer: sixteen `sdot` and one rounding, in f64. The
other kinds keep colibri's blocks of 32. On the kernel, at 32 rows: Q2_K 210 to 264 GMAC/s, Q3_K 189
to 327; at one row, 90 to 98 and 80 to 83. 2026-12-22, the Mac at rest, pairs in both orders:

| Prompt | Before, s | After, s | Gain |
|---|---|---|---|
| 2291 tokens | 48.5 53.8 50.7 50.6 | 42.0 41.7 40.4 40.8 | 19 % |
| an edit, 416 tokens | 7.77 7.90 7.90 | 6.15 6.24 6.03 | 22 % |

The texts are no longer all the same. Of ten prompts, the edit, `math` and `sql` write what they
wrote; the other seven take another word at a near tie, after 26 to 364 characters ("Old Thomas"
for "Captain Sarah", "-" for "1."), and go on as well. Neither reads better to the model: the mean of
minus the log likelihood it gives the long prompt's own text, token by token, went from 3.1380 to
3.1424, and the edit's from 1.8249 to 1.8105.

Then the steps after each block's sixteen `sdot`, which every row took alone: reducing its sums to
one, making floats of them in f64 and, for Q2_K, sixteen products more for the mins, a fifth of its
time. Four activation rows now take them together: their sums reduce into one vector and become
floats two to a vector by the same steps, and Q2_K's mins meet the four rows' sums in eight `sdot`
by lane, each sum split beforehand into two bytes. The output bits are the same. On the kernel, at
32 rows: Q2_K 263 to 310 GMAC/s, Q3_K 328 to 366. On the 2291 tokens, 2026-12-22: 40.9 to 39.0 s,
and run in turns 38.96 to 37.93 s: 3 to 5 %. All ten prompts write the same text. A longer series
failed: with about 3.5 GB of other programs open, the system compressed most of phoenix's 2.8 GB
and every run, before or after, took three to four times as long.

Tried and left out: reordering the activations so that one dot product sums four groups (fewer
instructions, no faster for Q2_K and Q3_K, whose sixteen groups end in one integer; it paid later
where each group's sum becomes a float, below), Apple's matrix unit through Accelerate (no faster
at the 64 rows an expert gets, other numbers, and only on a Mac), and the softmax's e^x in a loop of
its own, which the compiler then vectorises without shuffling lanes (the softmax 6 % faster,
attention 1 %).

2026-12-25, `4d2b581`, which keeps to `--ram 2.8` with 20 experts a layer: one run of each, the Mac in
use, with new prompts of the same kinds:

| Prompt | Reading, tok/s | Writing, tok/s | Peak, GB |
|---|---|---|---|
| code, 96 tokens | | 8.3 | 2.47 |
| chat, 96 tokens | | 14.5 | 2.39 |
| translation, 52 tokens | | 12.3 | 2.39 |
| 3145 tokens, then 32 | 56.2 | 9.0 | 2.58 |

## Reading a long prompt with Qwen3.6

Qwen3.6-35B-A3B UD-Q3_K_M, `--ram 3.8`, a prompt of 2338 tokens. Its experts' gate and up are
IQ3_XXS and their down IQ4_XS, but Q6_K in layers 34, 38 and 39; its attention, linear attention
and shared expert are Q8_0, in memory [Q6_K since 2026-12-29](#qwen36s-matrices-of-eight-bits-in-six). A
token of the prompt is 1.41 G products in Q8_0, 0.67 G in IQ3_XXS,
0.31 G in IQ4_XS and 0.03 G in Q6_K, all but the last in the generic kernel, which none of the work
above had touched: it unpacked a weight row into blocks and read each block back for every
activation row.

Three steps, each with the same output bits. Two weight rows go together from two activation rows
on, as Q4_K's to Q6_K's did. IQ3_XXS makes the signs of each 32 values in one vector, from their
seven bits and a count of them. And each quarter of a block, weights and activations alike, is
reordered so that its k-th vector holds bytes 4k to 4k + 3 of each of its four groups: four `sdot`
then sum each group in its own lane, with no pairwise additions. Q4_K and Q6_K take that last step
too.

On the kernel, at 32 rows: Q8_0 165 to 258 GMAC/s, IQ3_XXS 135 to 238, IQ4_XS 156 to 270, Q4_K 211
to 257, Q6_K 190 to 246; at one row IQ3_XXS 26 to 35, Q5_0 26 to 36 (its fifth bits in NEON), and the
rest the same. 2026-12-22, with the other programs closed, which still left up to 2.6 GB of phoenix
compressed at moments; pairs run in both orders, after a minute's rest:

| Engine | Prompt, s | tok/s |
|---|---|---|
| before, `a2c0637` | 58.1 57.3 55.6 56.3 | 40.9 |
| two rows, IQ3_XXS's signs | 44.4 44.6 45.0 44.6 | 52.4 |
| reordered | 39.1 40.6 42.1 41.9 | 57.1 |

The texts are the same. Writing after the prompt stays at 7.6 tok/s: a token is one activation
row, which only the IQ3_XXS step reaches, and of its 132 ms it waits 30 for the disk. Peak memory
went from 3.63 to 3.65 GB, the reordered copy of the activations.

## Writing with Qwen3.6

The same prompt, then 300 tokens. A trace of `0e949b7` writing, with 14 experts a layer: of a
token's 130 ms, 40 go in the experts, 29 waiting for the disk, 29 in linear attention, 15 in
attention (5 of them turning the whole history into floats again) and 7.5 in the output. The disk
read 88 % of the time, two reads at once 81 %, at 2.47 GB/s; read directly, 1.36 MB at a time, it
gives 2.5 GB/s with two threads and no more with three or four. With 10, 12 and 14 experts a layer
(`--ram` 3.55, 3.65 and 3.8, the same text) a token took 0.57 ms longer for each expert more it
read, which is one read's time. So writing waits for the disk, and a faster kernel turns into
waiting: IQ3_XXS at 35 GMAC/s instead of 26 saved 5 ms a token and added 3 of waiting.

Two changes give the experts more of the memory. Each layer's slots are as big as its experts:
layers 34, 38 and 39 have a Q6_K down projection and 1.66 MB experts, the other 37 have 1.36 MB
ones, and every slot took 1.66. And with an output of its own, the embedding stays in the file: a
token reads its row, 1.7 KB, where the 417 MB of the vocabulary's rows were held. 24 experts a
layer fit in 3.8 GB instead of 14, and the least memory goes from 3.47 to 2.96 GB. A simulation of
the cache with the traced choices, within 6 % of the reads at 10, 12 and 14, gave 23 % fewer reads
at 24.

At `--ram 3.8` the experts now take all of it, and this Mac, 8 GB with the Claude app open, has
about 3.7 GB free. The system compressed up to 1.5 GB of the engine while it wrote, and two pairs
of four were slower: 123 and 134 ms a token against 142, but 150 and 178 against 144 and 148.
Before, what it compressed was the untouched embedding. With 300 MB less, `--ram 3.5`:

| Engine | `--ram` | Experts a layer | ms a token | MB read a token | Peak, GB |
|---|---|---|---|---|---|
| `0e949b7` | 3.8 | 14 | 144 143 144 155 | 312 312 313 320 | 3.65 to 3.68 |
| now | 3.5 | 19 | 134 133 133 143 | 275 275 275 281 | 3.52 to 3.53 |

2026-12-23, pairs in both orders after a minute's rest; the last pair ran while the machine was
slower. Every pair is 7 to 8 % faster, 6.97 to 7.50 tok/s between medians, and the texts are the
same. The engine had 45 to 111 MB compressed while it wrote, the old one 470 to 800. The prompt
took as long, 38.9 to 53.7 s against 38.2 to 53.2, and read 31.4 GB instead of 31.9. The peak
passed the 3.5 GB it was given by 10 to 30 MB: see [Keeping to `--ram`](#keeping-to---ram).

A simulator of the cache with these timings, the disk's two reads at once, the cancellations
and each batch's computing, came within 2 % of the real runs at 10, 12, 14 and 19 experts a layer.
In it, what the engine does, guessing the next layer's 8 and a use counting half after 8 tokens,
beat every variant tried: guessing 4, 5, 6, 7, 10 or 12, or only above a probability; half-lives of
2 to 64 tokens, the least recently used, the most used; uses weighted by the router; more slots for
the layers that wait most. Guessing fewer reads less, but an expert not guessed is waited for whole. What did
pay, later, was [to guess with more to go by](#what-comes-next-with-more-to-go-by).
Reading an expert's two halves on two threads brings it in 0.78 ms instead of 1.06, but the disk
gives 1.74 GB/s instead of 2.58. What remains is computing, and where: the mixer's time passes 86 %
into the token's, the experts' 21 %.

Attention turned the whole conversation into floats every token, 5 ms after 2338 tokens. It now
reads the halves where they are kept, with the same bits. Runs after a minute's rest each,
`--ram 3.5`:

| Engine | ms a token |
|---|---|
| `11ac985` | 134 133 136 139 |
| halves read in place | 132 129 133 |

Three clean pairs, 2 to 6 ms faster each; a fourth ran while the screen was locked, which slows
everything 2.5 times. The longer the conversation, the more it saves.

## Keeping to `--ram`

Beside the weights, the conversation and the experts, the engine set aside a fixed 270 MiB for the
tokenizer and the buffers of a chunk of the prompt. Measured on 2026-12-23, the long prompt read in
chunks of 1024, as the system counts the process's memory and, apart, as the bytes in use:

| Model | Tokenizer | A chunk's buffers |
|---|---|---|
| Qwen3-Coder-30B-A3B | 145 MB, 31 in use | 177 to 211 MB, 114 in use |
| Qwen3.6-35B-A3B | 170 MB, 59 in use | 207 MB, 172 in use |

The allocator keeps most of what loading the tokenizer parsed, and a chunk's buffers once they are
freed. Qwen3-Coder had kept within 2.8 GB only because its experts left 74 MB unused at that length.
What is set aside now grows with the vocabulary and with the chunk's tokens times the hidden state,
fitted to these two models, and serving two turns of the long prompt, which keeps a copy of the
DeltaNet memories, took 85 MB more than `run`:

| Model | `--ram` | Experts a layer, before | Now | Peak, GB |
|---|---|---|---|---|
| Qwen3.6, `run` | 3.5 | 19 | 16 | 3.34 |
| Qwen3.6, serving two turns | 3.5 | 19 | 16 | 3.43 |
| Qwen3-Coder, `run` | 2.8 | 22 | 20 | 2.63 |

Fewer experts read more while writing. The long prompt and 300 tokens, against the engine before
this change, pairs in both orders after a minute's rest, 2026-12-23:

| Engine | `--ram` | Experts a layer | ms a token | MB read a token | Peak, GB |
|---|---|---|---|---|---|
| `f35db2a` | 3.5 | 19 | 129 131 134 | 273 to 274 | 3.51 |
| now | 3.5 | 16 | 138 138 134 136 | 294 to 295 | 3.35 to 3.36 |
| `f35db2a` | 3.5 | 19 | 130 130 129 129 | 273 | 3.51 |
| now | 3.65 | 19 | 128 129 127 129 | 273 | 3.51 to 3.52 |

At 3.5 the engine now writes 4 % slower, 7.31 tok/s against 7.64 between medians, and reads 8 %
more. At 3.65 it has the 19 experts and the speed it had at 3.5, and serving two turns of the long
prompt peaks at 3.60 GB. The prompt took as long, 38 to 41 s, and the texts are the same. A first
round of the pair at 3.5 had three runs in a row far slower than the rest, a prompt of up to 144 s
and a token of up to 379 ms. It was run again, leaving out the one run during which the screen was
locked, XProtect ran or Docker was on.

### Again, giving back what is freed

Two days and some thirty commits later the server passed its limit again: Qwen3.6 with `--ram 3.5`
peaked at 3.55 to 3.59 GB after one prompt. macOS keeps the large buffers that a program frees, for the
next ones, and counts them as the program's: here some 380 MB of them, empty. Now buffers over 1 MB are
pages of their own, which go back to the system as they are freed. With what was then needed beside the
weights, the conversation and the experts, serving two conversations in turns, prompts of 1100 to 2700
tokens in parts of 1024 (2026-12-25), what is set aside was fitted again:

| Model | Needed, MB | Set aside, before | Now |
|---|---|---|---|
| Qwen3-Coder-30B-A3B | 188 to 227 | 420 | 286 |
| Qwen3.6-35B-A3B | 269 to 271 | 445 | 321 |
| Gemma 4 E4B | 96 to 130, and 110 of rows that this file lets it halve | 562 | 316 |

The rest goes to the experts, and Gemma 4 with a context of 8192 tokens starts from 3.54 GB instead of
3.78. The same prompt of 1200 tokens and 64 more, before, now, now and before (`e5aa087`):

| Model | `--ram` | Writing before, tok/s | Now | Peak before, GB | Now | Now, serving |
|---|---|---|---|---|---|---|
| Qwen3-Coder | 2.8 | 10.31 10.17 | 10.85 10.64 | 2.62 | 2.65 | 2.75 |
| Qwen3.6 | 3.5 | 6.96 6.78 | 7.10 6.91 | 3.31 to 3.32 | 3.30 | 3.46 |
| Gemma 4 E4B | 3.8 | 15.43 15.86 | 15.68 15.84 | 3.32 to 3.35 | 3.17 to 3.18 | 3.23 |

### What loading and reading leave

In [the exam](#the-exam) the mobile Gemma 4 passed `--ram 2.9` by 35 MB, on 2026-12-27. Of its heap, 36 MB were
in use and 282 empty. macOS's heap takes nothing back of a freed buffer of 16 KB or more, whatever its
size, and `malloc_zone_pressure_relief`, which asks it to, does nothing. Most of it was from loading: the
library that reads the tokenizer makes its vocabulary four times over on the way, and leaves from 71 to 205 MB of
that behind, more or less each time. phoenix now reads the file straight into the vocabulary; and buffers
over 128 KB, not 1 MB, are pages of their own on macOS.

| Mobile Gemma 4, `--ram 2.9` | Before | Now |
|---|---|---|
| Reading the tokenizer | 0.66 s, 322 MB for a moment | 0.38 s, 171 MB |
| Empty in the heap, once loaded | 71 to 205 MB | 35 MB |
| Peak serving prompts of 659, 3490 and 212 tokens | 2.80 GB | 2.74 GB |
| The same after twenty prompts of 151 to 4729 | | 2.78 GB |

The buffers to read a prompt 1024 tokens at a time, 126 MB with Qwen3-Coder and 168 with Qwen3.6, are the experts'
now while nothing is read. More is set aside for all the rest: serving nine prompts in a row, of 206 to 4571 tokens
and 120 written after each, had left 16 and 13 MB of the limit, and now leaves 99 and 62. Before and now, in turns after
some seconds' rest, the same text:

| Model | `--ram` | After | Writing before, tok/s | Now | Experts found in memory |
|---|---|---|---|---|---|
| Qwen3-Coder | 2.8 | the long prompt, 40 tokens | 8.85 8.90 | 8.85 9.12 | 73.5 %, now 75.0 % |
| Qwen3.6 | 3.5 | an explanation, 200 | 8.13 8.01 | 8.38 8.23 | 68.7 %, now 70.9 % |
| Qwen3.6 | 3.5 | advice, in Spanish, 200 | 8.60 8.60 | 8.68 8.45 | 72.6 %, now 74.8 % |

Reading takes as long: 24.7 s twice with Qwen3-Coder, and 24.8 twice now; 32.3 and 32.4 with Qwen3.6, and 32.8 twice
now, as it has one expert a layer less for that. The experts' outputs take turns in the same pages: with new ones for
each, now that those of 128 KB do not come from macOS's heap, reading took 3 % longer.

## Behind colibri's server

`coli serve` with each engine in turn, the same chat requests, greedy, 100 tokens, three alternated
runs. C had 18 experts a layer (`--cap 18`) and Rust the 22 that fit in 2.8 GB, so it also used more
memory: 2.69 GB against 2.48. The file cache was not emptied.

| Prompt | C, tok/s | Rust, tok/s | Gain | Whole answer |
|---|---|---|---|---|
| code | 3.25 3.20 3.04 | 8.08 7.58 7.44 | 2.4x | 35.9 s, 15.4 s |
| translation | 3.49 3.39 3.33 | 9.91 9.20 9.16 | 2.7x | 34.2 s, 12.5 s |

Since then the engine leaves 30 MiB more for its work, which is 21 experts a layer. A 2291-token
prompt, its second turn and a new conversation, twice over: 2.78 GB at most. The second turn started
to answer in 1.4 s, the first in 60 to 63 s.

## Same answers?

Until Q2_K and Q3_K summed in integers (above), the chat and long-prompt texts were identical to
C's. Fed the same tokens, the two engines chose the same next token 190 times of 192; the other two
were near ties. The last float bits differ, and at a rounding tie the int8 activations turn that
into a score difference of 0.1 to 0.3 rms, like the one between the C engine and its own float
reference (`GQ_EXACT=1`). Those two kinds now meet activations rounded per 256 rather than per 32:
the test model's scores move by up to 0.36 from C's, its tokens stay the same, and longer texts
part at near ties with the same likelihood.

## Reading ahead

While a layer computes, the experts the next one will likely choose are read: the next layer's
router is applied to the state it has so far ([since 2026-12-29](#what-comes-next-with-more-to-go-by), with
what this layer's experts in memory add to it). Over 96 tokens, what this finds of the reads each
layer needs is 80 % (code), 78 % (chat) and 81 % (translation), and 79, 76 and 82 % of the reads it
starts are right.

Three alternated runs, but the last row's, which are not alternated; `--ram 2.8`, 96 tokens (48 in the
last row). The texts are identical.

| Prompt | Before, tok/s | After, tok/s | Gain between medians |
|---|---|---|---|
| code | 6.81 7.34 7.36 | 9.69 10.17 9.57 | 32 % |
| chat | 10.04 10.14 10.04 | 12.96 12.49 12.50 | 25 % |
| translation | 8.60 8.28 8.61 | 11.05 10.85 11.58 | 28 % |
| after 2291 tokens | 5.86 5.76 | 7.14 7.54 7.72 | 30 % |

A token reads 225 MB instead of 200 (code) and waits 39 ms for the disk instead of 72. One earlier
run of the long prompt gave 4.43 tok/s: its computing took twice as long, so the machine was slowed.
Peak memory: 2.59 GB, and 2.74 after the long prompt, with 40 MiB more set aside than "before".

Tried and left out: more or fewer experts than a layer uses (4, 6, 10, 12: slower), two layers ahead
(within the noise), 1, 3, 4 and 6 read threads (2 is the best), 3 to 8 compute threads (no gain over 4).

## Guessing what follows

When the last tokens already appear earlier in the text, what followed them there is checked in the
same step as the next token: one guess after 12 that repeat, or after 2 in a model without experts, and
one more for each token beyond, up to 31. The model's own choice decides every token, so the text is the
same. Gemma 4 with its drafter [checks more](#few-tokens-at-once-again).

That is so [since 2026-12-29](#copying-passages-again), and for Qwen3.6 too. What follows was measured with
Qwen3-Coder and the rule of before, 4 guesses after 16 tokens.

Checking 7 tokens costs as much as 5 one at a time, because each token routes to its own experts.
So the guesses pay only while a passage is copied, and a wrong one costs: guessing after 3 or 6
matching tokens made code, chat and SQL up to 20 % slower.

200 tokens, `--ram 2.8`, three runs, the version without guesses always first:

| Prompt | Without, tok/s | With, tok/s | Change | Steps with |
|---|---|---|---|---|
| rename two variables in 60 lines of Rust | 6.68 6.71 7.30 | 10.32 10.08 9.57 | +50 % | 41 |
| code | 9.58 9.28 9.61 | 9.25 8.43 9.26 | -3 % | 199 |
| chat | 12.74 11.88 12.92 | 12.23 12.65 12.55 | -2 % | 196 |
| translation | 11.64 11.29 11.45 | 11.25 11.24 11.62 | -2 % | 191 |
| SQL | 7.95 8.66 8.48 | 7.84 8.21 8.25 | -3 % | 194 |

"Steps" are the forward passes for 199 tokens: 199 means nothing was guessed. Code was 3 % slower
all the same while reading the same bytes, and the second program always ran warmer, so these
small losses are mostly the order of the runs. Through `coli serve`, the same edit gave 300 tokens
in 73 steps, 10.2 tok/s. A longer edit gains more: the guesses grow to 31 tokens a step.

## Gemma 4 E4B in 3.8 GB

gemma-4-E4B-it Q4_K_M, 2026-12-23, `--ram 3.8`. Its weights take 2.99 GB in memory: its table of an
embedding of each token for every layer, 1.94 GB, stays in the file, as do the keys and values of the
18 layers that use other layers'. The long prompt, 2431 tokens, and 64 more with `run`; serving, three
turns of it that end at 7384 tokens:

| Parts of | `run`, GB | Serving, GB |
|---|---|---|
| 1024, before | 3.76 | 3.82 |
| 512, before | 3.50 | |
| 256, before | 3.43 | |
| 1024, now | 3.55 | 3.64 |
| 512, now | 3.44 | |
| 256, now | 3.43 | |

Its FFN is 10240 wide, four times its hidden state, and the embeddings of a row for every layer 10752:
besides the weights and the conversation the engine held 657 MB in parts of 1024, and serving went
22 MB over `--ram`. A part goes through the FFN and those embeddings in blocks of 256 rows now: 445 MB
in parts of 1024. The texts are the same. The speeds were taken with the screen locked, so only
roughly: reading 73.4 to 76.6 tok/s before and 73.5 to 73.6 now, writing 12.5 to 12.6 and 12.3 to 12.4.
What is set aside counts a block now, and a context of 8192 tokens needs 3.76 GB; 3.78 with the copy
of the window of [the next turn](#the-next-turn).

### Against llama.cpp

The same tokens as llama.cpp b13660's `llama-tokenize` for 20 texts, and the same prompts as its
`/apply-template` for seven conversations, with tools, calls and their answers, and thinking; since
2026-12-30 all but one, [on purpose](#what-gemma-said-before-a-call). Given
the 200 tokens that llama.cpp wrote on the CPU after each of three requests, the probabilities of
the 10 likeliest at each step from llama.cpp on the M1's GPU, which does not round the activations
to int8, and on its CPU, which rounds them in blocks of 256 for the K kinds; for each, how far apart
at nine steps in ten, how many steps more than 0.05 apart, and how far at most:

| Request | phoenix from the GPU | phoenix from the CPU | The CPU from the GPU |
|---|---|---|---|
| sky colours, Spanish | 0.017, 0, 0.036 | 0.029, 7, 0.082 | 0.028, 7, 0.093 |
| an LRU cache in Python | 0.011, 0, 0.035 | 0.026, 5, 0.102 | 0.022, 8, 0.109 |
| a tank's pipes | 0.006, 0, 0.042 | 0.016, 7, 0.109 | 0.012, 6, 0.115 |

phoenix picks the GPU's likeliest at all 600 steps. llama.cpp's CPU picks another at 7, where the
GPU's two likeliest are within 0.04 and its own rounding widens that up to 0.19: there phoenix and
the CPU differ. Before the kernels of [reading with Q4_K and Q6_K](#reading-with-q4_k-and-q6_k),
phoenix was as far from the GPU: 0.017, 0.009 and 0.007 at nine steps in ten.

Since a prompt's attention goes to [the matrix unit](#reading-it-on-the-matrix-unit) phoenix picks the GPU's
likeliest at 597 of the 600, and the other three are near ties too; it is as far from it as before, 0.017, 0.015 and
0.007 at nine steps in ten. Writing [with its drafter](#with-its-drafter) changes nothing of this.

Served, it asked for the weather tool as both OpenAI's and Anthropic's APIs say, with the city and
the days, and then answered from what the tool gave. Thinking on the tank's problem, it wrote 1715
characters of thoughts to llama.cpp's 1819, beginning with the same words; both found 36/7 hours.

### Speed

The long prompt and 300 tokens after it, with `phoenix run` at `--ram 3.8` and with llama.cpp
b13660's `llama-completion` on the CPU alone (`-dev none -ngl 0`), both on 4 threads and greedy.
2026-12-24, the screen unlocked and nothing else running, pairs in both orders after a minute's
rest:

| Engine | Prompt, s | Reading, tok/s | Writing, tok/s | Peak |
|---|---|---|---|---|
| phoenix `91723f6` | 29.5 30.2 30.4 30.5 | 80.6 | 12.9 to 13.1 | 3.47 to 3.56 GB |
| llama.cpp | 19.5 19.6 19.4 19.3 | 125.1 | 13.9 to 14.1 | 3.27 GB |

llama.cpp reads the prompt 1.55 times as fast and writes 8 % faster. The two texts are the same for
63 tokens; at the 64th, llama.cpp's two likeliest, " knobs" and " runtime", are 0.240 and 0.210, and
phoenix takes the second.

### Reading with Q4_K and Q6_K

Of phoenix's 30 s, `sample` put 77 % in the kernel of Q4_K and Q6_K, and of llama.cpp's 19 s, 80 %
in its own: 23.3 s against 15.6 for the same products, as both leave out the rows before the last in
the 18 layers that keep no keys. llama.cpp reorders the weights eight rows at a time as it loads
them and multiplies four rows of the prompt by eight of the weights at once, with its sums in
registers; phoenix took two weight rows against one of the prompt, its sums in memory, and made
floats every 16 values. The F32 and BF16 products of the embeddings for every layer took 2.6 s
against about 1.4, and attention 1.3 against about 0.5.

Now eight weight rows go against four activation rows too: each block of the eight is reordered as
llama.cpp's once for every activation row, its codes multiplied by lane (`vdotq_laneq_s32`), and the
sum of each 32 values is an exact integer that becomes a float once. With one activation row, as in
writing, four weight rows go at a time. On the kernel alone (`cargo bench --bench kernels`, 4
threads, rows of 2048), the two binaries one after the other, GMAC/s:

| | 1 row | 32 rows | 128 rows |
|---|---|---|---|
| Q4_K, before | 88.5 | 263.1 | 241.1 |
| Q4_K, now | 96.1 | 279.1 | 329.9 |
| Q6_K, before | 72.5 | 248.5 | 231.3 |
| Q6_K, now | 69.9 | 272.6 | 332.0 |

A part of the prompt gives the kernel 128 rows at a time, and 64 weight rows a thread. Rounding the
activations again in blocks of 256, as llama.cpp does for these kinds, made 365 and 374 GMAC/s of
128 rows, but put phoenix as far from llama.cpp's GPU as llama.cpp's CPU is: 0.026, 0.022 and 0.015
at nine steps in ten, and 8, 4 and 5 steps more than 0.05 apart. Rounded by 32, as colibri does,
phoenix is twice as close, so it stays so. Qwen3.6, whose output layer is Q6_K, wrote the same 150
tokens as before, at the same speed; over the 81 answers of [the exam](#the-exam), 17 changed.

The long prompt and 300 tokens as in [speed](#speed), the three engines in turn after a minute's
rest each, 2026-12-24 at 9:32, the screen unlocked; in the first run and the last, other programs
took up to 1.3 cores:

| Engine | Prompt, s | Reading, tok/s | Writing, tok/s | Peak |
|---|---|---|---|---|
| phoenix before, `91723f6` | 31.6 31.8 31.2 31.6 | 77.0 | 12.5 to 12.6 | 3.48 to 3.55 GB |
| phoenix now, `5ddc449` | 23.5 21.7 22.1 22.1 | 110.8 | 12.2 to 12.4 | 3.54 to 3.56 GB |
| llama.cpp | 20.2 20.2 19.9 19.7 | 121.6 | 13.6 to 14.0 | 3.27 GB |

Without the two runs that others shared, phoenix reads the prompt at 110.8 tok/s, in 31 % less time
than before, and llama.cpp now reads 1.10 times as fast instead of 1.55. Writing is 1.6 % slower;
the Q6_K kernel lost 3.6 % with one row. The two phoenix texts are the same for 770 characters, and
each engine wrote the same text all four times.

### Writing

A short request and 400 tokens, with the screen locked: a token took phoenix 89 ms and llama.cpp
73. In `sample`, the products of Q4_K and Q6_K by the one activation row took 65 ms against 45; the
F32 and BF16 products of the embeddings for every layer 9 ms against 9, phoenix's mostly in making
room for 32 rows of floats at a time and copying them; the threads waited about 11 ms against 15.
Three changes, each with the same text to the bit:

1. One activation row takes each float weight row straight from its bytes, and five loops over a
   single row stay on one thread (`b27d334`).
2. The Q4_K, Q5_K and Q6_K weights that stay in memory are reordered when they are loaded, eight
   rows at a time and in place, as llama.cpp reorders its own: eight rows are one run of memory and
   16 bytes hold four codes of each of four rows (`bb1f0e5`). Loading takes 2.3 s instead of 1.7.
3. The reordered blocks' d and dmin become floats eight at a time, not one by one (`64e1f26`).

The short request and 300 tokens, each binary against the one before in turn, the screen locked;
then the long prompt and 300 tokens:

| Engine | Short: ms a token | tok/s | After the long prompt, tok/s |
|---|---|---|---|
| phoenix `5ddc449` | 77 to 79 | 12.7 to 13.0 | 12.3 |
| 1, `b27d334` | 71 to 72 | 13.9 to 14.1 | |
| 2, `bb1f0e5` | 63 to 64 | 15.7 to 15.8 | |
| 3, `64e1f26` | 61 | 16.4 | 15.2 |
| llama.cpp | 65 to 68 | 14.6 to 15.4 | 13.6 |

phoenix writes 27 % faster than before, and 12 % faster than llama.cpp after the long prompt. A
token reads the 2.99 GB of weights at about 49 GB/s, of the M1's 60 or so. On the kernel alone,
one activation row: Q4_K 96 GMAC/s, reordered 103; Q6_K 70 and 72. Splitting attention among the
four threads would save less than 1 ms a token at 2700 positions, as it is 1.5 to 2 ms of them.

### Reading, again

With the screen locked, `bb1b030` took 25.7 s over the long prompt in `sample`: 68 % in the kernel
of Q4_K and Q6_K, 14 % in the F32 and BF16 products of the embeddings for every layer (2.6 % of it
only in transposing what each product gave), 7.5 % in attention, and 3 % in filling scratch memory
with zeros and copying it. llama.cpp hands its products of floats with 32 rows or more to
Accelerate, whose `cblas_sgemm` runs on the M1's matrix unit. phoenix stays on the cores, and on the
same bits (`5c8c1d3`):

1. The products of floats take two rows of the prompt against two weight rows at once, a product
   and then a sum in each lane as `dot` makes them, with eight weight rows in the first-level cache
   while the prompt's rows go past them.
2. Every product of several rows writes each output in its place, instead of a copy that was then
   transposed.
3. The tiles of the reordered Q4_K, Q5_K and Q6_K weights make each block of eight rows ready in
   place, and keep their sums and activation rows on each thread from one call to the next.

On the kernels alone (`cargo bench --bench kernels`, 4 threads), GMAC/s:

| | Before | Now |
|---|---|---|
| BF16, 10752 rows of 2560, by 256 rows | 47.8 | 82.0 |
| F32, 256 rows of 2560, by 256 rows | 47.2 | 83.1 |
| F32, 2560 rows of 256, by 256 rows | 50.3 | 65.8 |
| Q4_K reordered, by 32 rows | 326 | 367 |
| Q4_K reordered, by 128 rows | 374 | 392 |
| Q6_K reordered, by 32 rows | 304 | 351 |
| Q6_K reordered, by 128 rows | 354 | 390 |

The long prompt and 300 tokens, the three engines in turn after a minute's rest, 2026-12-24 at
17:21, the screen locked, so that only the comparison holds:

| Engine | Prompt, s | Reading, tok/s | Writing, tok/s |
|---|---|---|---|
| phoenix before, `bb1b030` | 21.36 20.82 20.87 20.88 | 115.9 | 15.1 |
| phoenix now, `5c8c1d3` | 19.45 18.72 18.84 19.22 | 127.6 | 14.6 to 15.1 |
| llama.cpp | 19.86 19.78 19.85 19.79 | 122.6 | 13.0 to 13.7 |

phoenix reads the prompt in 9 % less time than before and 4 % less than llama.cpp, and writes the
same text. The peak footprint was 3.45 to 3.55 GB with either binary, from run to run. Attention
stays as it was: it adds in f32 close to what the cores can do, where llama.cpp adds in f16.

### Writing, again

Timed phase by phase, the screen locked, a token of a short request took 61 ms at `38867c1`: the
products of the feed-forward layers 39, the scores 6.6, the queries, keys and values 4.4, the
attention's output 3.2, the embeddings for every layer 3.3 and 1.9 more before the layers, and
attention 1.2. The big products read their weights at 51 to 57 GB/s; the small ones at about 35,
as each spent tens of microseconds in handing its rows to the threads and waiting for the last.
Four changes, each with the same text to the bit:

1. F32 rows whose values are all BF16 ones are kept as BF16 when loaded: Gemma 4's inp_gate and
   proj, 220 MB read a token, were trained in BF16, so they take half the memory and half the reads
   for the same products, and Gemma 4 holds 110 MB less (`cf57deb`). The memory a model is said to
   need still counts them as F32.
2. The likeliest token in two passes, the highest score and then where it first is: 0.26 ms a token
   became 0.05 (`f88d9bb`).
3. The queries, keys and values go at once; each token's row of the table of embeddings for every
   layer comes from the disk while the token is projected, where the four threads waited 0.7 ms for
   it; and activations are rounded in blocks of 256 only for Q2_K and Q3_K, which alone take them
   (`3e5b899`). The int8 activations of an input are made with it, no longer when a product first
   wants them: two products that went at once could leave the thread that made them waiting for
   itself.
4. With one activation row, GELU goes in the product of gate and up, and the cap of the scores in the
   output's, as each part of the outputs is made (`a87827e`).

A short request and 300 tokens, each binary against the one before in turn:

| Engine | ms a token | tok/s |
|---|---|---|
| phoenix `38867c1` | 61 | 16.3 to 16.4 |
| 1, `cf57deb` | 60 | 16.7 |
| 2 and 3, `3e5b899` | 56 to 57 | 17.6 to 17.8 |
| 4, `a87827e` | 55.7 | 17.9 to 18.0 |

The long prompt and 300 tokens, the three engines in turn after a minute's rest, 2026-12-24 at
19:07, the screen locked:

| Engine | Prompt, s | Reading, tok/s | Writing, tok/s | Peak |
|---|---|---|---|---|
| phoenix `bb1b030` | 21.49 21.00 20.91 21.77 | 114.2 | 15.0 to 15.1 | 3.46 to 3.48 GB |
| phoenix `a87827e` | 18.72 18.48 19.59 18.41 | 129.3 | 16.3 to 16.4 | 3.33 to 3.34 GB |
| llama.cpp | 19.76 19.92 19.94 19.91 | 122.2 | 13.3 to 13.6 | 3.27 GB |

After the long prompt, phoenix writes 8.5 % faster than in the morning and 21 % faster than
llama.cpp, holding 130 MB less, and the same text as before. Timed again, a token of the short
request spends about 5 ms more than reading its weights at the kernel's speed would take: rayon
hands out some 300 small products a token, each with tens of microseconds of waiting.

### A team of threads

So with one row, as in writing, the pool's threads now go through a token's layers together, as
llama.cpp's do (`587f1b7`): each takes parts of 32 rows of every product as soon as it is free, and
they wait for one another at a barrier, spinning a while and then giving the core away, between one
product and the next; what lies between products each does on its own. The same text, and the same
memory once each thread's buffers were made once a token: made and dropped layer after layer, they
left the allocator holding 100 MB more.

Against `a87827e`, each in turn:

| The Mac | `a87827e`, tok/s | Team, tok/s |
|---|---|---|
| Quiet, the screen unlocked | 17.86 to 18.00 | 18.37 to 18.51 |
| The screen locked, its wallpaper's video on | 17.23 to 17.96 | 17.52 to 18.38 |
| One core taken by another program | 16.61 to 16.63 | 16.57 to 17.24 |
| Four cores taken by other programs | 8.30 to 8.37 | 12.39 to 13.02 |
| After the long prompt | 16.49 to 16.51 | 16.12 to 16.87 |

On a quiet Mac a token takes 54.2 ms instead of 55.7, less than the 4 ms it waited: the members
still wait for one another at some 300 barriers a token, and each doing on its own what one did
before takes as long as one did. Where other programs hold the cores, rayon's threads fall asleep between products and
wait to be woken, and the team writes half as fast again.

### With its drafter

Google publishes with gemma-4-E4B-it a small model that guesses what it is going to write,
[gemma-4-E4B-it-assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant): four layers that attend to
the keys and values that Gemma keeps, starting from the state that gave the last token. Gemma checks up to
three guesses in the step of the next token and keeps those that it would have written. Eight requests of 32 to
290 tokens and 150 tokens after each, and the long prompt and 300, with `phoenix run --ram 3.8`; each pair in
turns, 2026-12-26, the Mac on battery with its screen locked:

| Request | Alone, tok/s | With it | Steps | | Peak, GB |
|---|---|---|---|---|---|
| JSON: eight capitals | 18.1 | 38.8 | 149 to 46 | 2.1 times | 3.00 to 3.08 |
| a web page | 18.1 | 39.2 | 149 to 46 | 2.2 times | 2.99 to 3.10 |
| a Python class and its tests | 18.3 | 35.5 | 149 to 57 | 1.9 times | 3.00 to 3.08 |
| a change in a file | 18.9 | 30.5 | 134 to 61 | 1.6 times | 3.06 to 3.13 |
| a Rust function and its tests | 18.2 | 29.4 | 149 to 66 | 1.6 times | 2.99 to 3.10 |
| advice, in Spanish | 18.4 | 29.1 | 149 to 78 | 1.6 times | 2.98 to 3.08 |
| a summary, in Spanish | 17.9 | 28.6 | 149 to 75 | 1.6 times | 2.98 to 3.07 |
| an explanation | 18.3 | 25.6 | 149 to 93 | 1.4 times | 3.00 to 3.07 |
| after the long prompt | 16.5 | 26.3 | 299 to 139 | 1.6 times | 3.25 to 3.33 |

**The same text.** All nine are, byte for byte, and so are the 17 answers of a server to the first eight, greedy
and with a temperature of 1 and a seed, and to one that had to follow a schema. A step gives each token the
scores that it would have alone, to the bit, so what is picked from them is the same.

**What a step takes.** Its weights, 2.99 GB, come from memory once for up to four tokens, and that is most of what
one takes. After 1214 tokens, ms:

| Tokens in the step | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Before | 57 | 87 | 117 | 119 | 178 | 171 |
| Now | 57 | 63 | 74 | 88 | 137 | 170 |

Each guess takes 0.5 ms more. After its first four tokens a step goes past the weights again, so no more than
three are checked. After 6555 tokens they take 64, 73, 87 and 106 ms, and took 68, 74, 98 and 114 while each token
of the step read the conversation on its own. They have taken less [since](#few-tokens-at-once-again).

**When it guesses.** Its first guess after a token is right 72 times of 100 in these texts, and it says how likely
each one is: those it calls 0.9 likely or more are right 93 times of 100, and below that they are right less often
than it says, 38 of 100 between 0.5 and 0.6. One is checked if it is likelier than 0.3, two if both together are
likelier than 0.6, and three than 0.75, which is about the best of a grid tried on the guesses recorded in the eight
texts; chosen for each text from the other seven, they take the same time. With 0.5 for the three a token takes 1 %
longer, and 3 % with a temperature of 1. Since `1a2d65e`, where another guess costs less, they are 0.2, 0.35 and 0.5.

**The memory.** The file has 159 MB in BF16. It is kept as Q8_0, 85 MB, and guesses as well: after 664 tokens of
four of the texts it offered 605 first guesses and 408 were right; in 32-bit floats, 609 and 411. With `--ram 3.8`
it fits beside a context of up to some 18,900 tokens. Serving three turns that end at 7988 tokens with `--ram 3.65`,
about the least that leaves it room in a context of 8192, the peak was 3.44 GB, and 3.36 without it; the same
answers.

**A passage that is copied** is guessed from the text itself, once 16 tokens have been repeated; until then the
drafter does it. A class of 29 lines with a method renamed, 220 tokens: 38 tok/s alone and 55 with it. A file of 72
lines with a struct renamed: 48 and 57. A text with its spelling corrected: 19 and 35. Up to 31 tokens at once were
checked then; [now](#few-tokens-at-once-again) up to 95, if the drafter agrees.

The file measured has the SHA-256 `12875062fc25c51e8fa9b62abd2de7ad48b7d63f8559d5d604fbd5a3d6bcff16`.

### Few tokens at once, again

Two changes of 2026-12-27, with the drafter, `phoenix run --ram 3.8` and each pair in turns, the Mac on battery.
Every answer below is the same with either engine, byte for byte.

**A step takes less** (`1a2d65e`). Every thread made the norms, the sums and the rounding to int8 of every row, as
each needs all of them for its part of the next product; now each row is one thread's, and the others take it
rounded. And the kernel of Q4_K and Q6_K for a few rows keeps sixteen sums in registers, enough for the four
products that the M1 makes in a cycle. After 200 tokens, ms:

| Tokens in the step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Before | 53.1 | 59.2 | 69.0 | 84.2 | 116.6 | 132.4 | 145.2 | 162.8 |
| Now | 51.7 | 57.1 | 63.8 | 75.5 | 103.3 | 114.3 | 127.3 | 141.3 |

The eight requests of before, 200 tokens after each, and the long prompt and 300, `9fa322a` against `daf8e41`; the
summary three times and the long prompt four:

| Request | Before, tok/s | Now | | Peak, GB |
|---|---|---|---|---|
| a web page | 41.5 | 45.0 | +8 % | 3.08 to 3.11 |
| JSON: eight capitals | 38.5 | 41.9 | +9 % | 3.10 to 3.07 |
| a change in a file | 35.4 | 39.7 | +12 % | 3.18 to 3.23 |
| a Python class and its tests | 36.1 | 38.1 | +6 % | 3.08 to 3.10 |
| a Rust function and its tests | 31.4 | 34.8 | +11 % | 3.10 to 3.10 |
| a summary, in Spanish | 28.2 | 31.2 | +11 % | 3.08 to 3.08 |
| advice, in Spanish | 27.5 | 29.7 | +8 % | 3.10 to 3.07 |
| an explanation | 25.9 | 28.0 | +8 % | 3.08 to 3.07 |
| after the long prompt | 27.2 | 28.4 | +4 % | 3.34 to 3.35 |

Without the drafter it writes 19.0 to 19.3, so it makes the first eight 1.5 to 2.4 times as fast.

**A passage that is copied** (`daf8e41`). Each of a hundred tokens at once costs a sixth of one by itself, but guesses
past the point where the answer leaves what it copies are lost, and that is where most were wrong. So the
drafter is asked there too. When its first eight guesses are what the text repeats, 15 tokens are checked after 16
that repeat, two more for each one beyond, and up to 95; if they are not, its own guesses count. And none goes past
the end of the turn. The rule was chosen among some 2,400 by replaying the guesses recorded in seventeen requests to
copy or edit something. Those went from 48.6 to 53.8 tok/s on average, from 9 % less to 35 % more, against `1a2d65e`.
Eight requests more, written once it was chosen:

| Request | Before, tok/s | Now | |
|---|---|---|---|
| a README with one section rewritten | 57.3 | 71.8 | +25 % |
| a stylesheet in other colours | 45.4 | 51.1 | +13 % |
| a React component with one more property | 52.8 | 57.9 | +10 % |
| a Rust file that returns its errors | 43.3 | 46.7 | +8 % |
| a Java class with a method renamed | 56.1 | 59.7 | +7 % |
| a workflow with newer versions | 44.1 | 46.5 | +6 % |
| a shopping list put in order | 40.8 | 40.9 | 0 % |
| a story with other names | 44.4 | 43.6 | -2 % |

The longer the copy, the more: a Rust file of 8.5 KB with a type renamed was written at 58.8 tok/s with `9fa322a`, and
now at 76.3.
The scores after 96 tokens would take 100 MB, so they are made 48 at a time, as they are asked for: the peaks of the
25 requests were 3.12 to 3.31 GB and are 3.11 to 3.28. With `--ram 3.4` and `--chunk 64`, about the least that leaves
the drafter room, 3.25.

**Left out**, with the same bits too:

- The GPU in steps of a few tokens. Handing work over with the events that Metal documents takes 140 µs, 84 times a
  step. At best 4 tokens took 103 ms, where the CPU alone takes 75, and 8 took 136, where it takes 140.
- The four slow cores. If the fast ones wait for them, a token takes 67 ms and not 54, and four 77 and not 75. As
  helpers that nobody waits for, they save 1 to 4 % with four tokens and 4 to 6 % with eight, but one takes 62 ms.
- The team of threads in steps of 9 to 47 tokens: 16 took 311 ms, where they take 246.
- Copying after 32 tokens that repeat, more of them for each one beyond, without asking the drafter: 9 % more on
  average on the nine requests that the rule was chosen on, but 3 % on the next eight, and 21 % less in one of them.
- Going on with a copy a few tokens after a change, before 16 repeat again: no better, replayed on the seventeen.

### Google's mobile format

2026-12-27. Google trained gemma-4-E4B-it again for phones, and publishes it as
[gemma-4-E4B-it-qat-mobile-transformers](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers): whole
numbers of 4 bits with a scale for each row, of 8 in two small matrices of each layer, and of 2 in the vocabulary
and in the table of an embedding for every layer. Each product rounds its inputs and its outputs to 8 bits, with
scales that were fixed in training. A token reads 2.25 GB of weights and not 2.99, and a product is a sum of whole
numbers with one step in floats at its end, so any processor and the GPU give the same bits in whatever order they
add. `phoenix import` keeps the weights as they are, eight rows together. A tiny model of the same shape gives the
scores that a pass written apart in Python gives, from the formulas of transformers.

After 200 tokens, ms, the medians of twelve passes:

| Tokens in the step | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| Q4_K_M | 52.0 | 56.7 | 63.0 | 74.4 | 102.4 | 114.6 | 141.6 |
| Mobile | 40.6 | 43.8 | 47.5 | 52.7 | 69.3 | 76.5 | 92.2 |

The eight requests of [the drafter's section](#with-its-drafter), 200 tokens after each, both with the drafter and
`--ram 3.8`, in turns, the Mac plugged in; and the long prompt and 100, twice:

| Request | Q4_K_M, tok/s | Mobile | | Peak, GB |
|---|---|---|---|---|
| JSON: eight capitals | 37.4 | 50.6 | +35 % | 3.09 to 2.53 |
| a change in a file | 34.9 | 45.1 | +29 % | 3.21 to 2.63 |
| an explanation | 25.2 | 30.0 | +19 % | 3.10 to 2.53 |
| a summary, in Spanish | 27.3 | 32.1 | +17 % | 3.10 to 2.53 |
| a Rust function and its tests | 33.9 | 39.6 | +17 % | 3.10 to 2.54 |
| advice, in Spanish | 27.9 | 31.8 | +14 % | 3.10 to 2.53 |
| a Python class and its tests | 37.7 | 39.9 | +6 % | 3.11 to 2.53 |
| a web page | 35.3 | 36.9 | +5 % | 3.10 to 2.53 |
| after the long prompt | 28.5 28.5 | 35.4 35.4 | +24 % | 3.35 to 2.78 |

The long prompt was read at 261 and 268 tokens a second, and at 415 and 425 with this model, which reads it 1.8 times as
fast with the GPU as without. The short ones, 1.4 to 1.7 times as fast. With `--ram 2.9`, about the least that leaves
the drafter room, the long prompt gives the same text in as much time, and the peak is 2.77 GB.

**The drafter guessed worse** in this table. It was trained with the other Gemma: its first guess is right 37 to 76
times of 100 in the eight texts, and with the Q4_K_M 50 to 92. [Fitted to this
one](#the-drafter-fitted-to-the-mobile-version), 49 to 87, and this Gemma writes the eight 1.3 times as fast as the
Q4_K_M, at 36 to 61 tokens a second.

**What it answers** is not what the Q4_K_M answers. So far:

- 25 short tasks that a program marks, in Python, SQL, JSON, sums and Spanish: 21 right, and 22 with the Q4_K_M; 112 s
  and 210.
- [The exam](#the-exam)'s 81: 46 right, and 49 with the Q4_K_M, which may be chance.
- How well it foresees 500 tokens of four texts that neither has written, as the answer to a request for them; the
  mean of -ln p, less is better:

| Text | Q4_K_M | Mobile | The likeliest token is the right one | |
|---|---|---|---|---|
| a README, in English | 3.22 | 2.43 | 53 % | 54 % |
| a roadmap, in Spanish | 4.42 | 3.55 | 36 % | 40 % |
| a Rust file | 3.03 | 2.49 | 55 % | 55 % |
| a Python script | 1.99 | 1.73 | 65 % | 67 % |

- The same four on their own, outside a conversation: 3.39, 4.84, 2.95 and 2.28 with the Q4_K_M, and 3.58, 6.82, 4.03 and
  3.36 with this one. It was trained to converse, and continues a plain text worse.

**Left out:** images and sound, which phoenix does not take; and a kernel for x86, where these weights go through the
reference's steps, to the same bits and slowly.

The file measured has the SHA-256 `391946da2e0bec22288e9fe50a4d31d2401c9570ba3baaf0ba43d644dadeb1d4`.

### Between the products

2026-12-27, for both Gemmas. What a step does besides multiplying by its weights took 8 of its 43 ms with one token in
the mobile version, and 19 of 56 with four. Four changes, to the same bits:

- **Fewer waits.** The threads wait for one another ten times a layer, where they waited fifteen: a part of the
  attention is now the scores of a row's queries that share keys and then what they give, and a part of a layer's own
  embedding goes as far as its rounding. 1 % less.
- **Values that stay in the cache.** Attention adds the values of 32 positions at a time to all the columns, and not
  those of 256 to 16 columns. After 3000 tokens the layers without their products took 5.8 ms with one token and 15.6
  with four, and now 5.4 and 13.6. The other families write with it too.
- **Words known already.** For each token every layer adds something of its own: a row of a table on the disk, and a
  product with 55 MB of BF16. A token has the same wherever it is, so that of the last 128 different ones is kept, in
  5.5 MB: of the tokens of 173 answers, 54 of 100 were among them. And a prompt has it made once for each different
  token.
- **Scores that nobody asks for.** Gemma's cap on its 262,144 scores, a tanh each, is for the tokens that are picked
  from them, and not for those after a guess that was wrong.

The eight requests, 200 tokens after each, with the drafter, in turns, `bb28b1e` and now:

| Request | Q4_K_M, tok/s | Now | | Mobile, tok/s | Now | |
|---|---|---|---|---|---|---|
| JSON: eight capitals | 41.8 | 43.2 | +3 % | 54.7 | 57.0 | +4 % |
| a change in a file | 37.4 | 38.4 | +3 % | 46.2 | 47.5 | +3 % |
| a web page | 42.7 | 43.8 | +3 % | 40.8 | 43.1 | +6 % |
| a Rust function and its tests | 34.4 | 35.3 | +3 % | 40.5 | 41.9 | +4 % |
| a Python class and its tests | 38.3 | 39.8 | +4 % | 40.4 | 41.8 | +4 % |
| a summary, in Spanish | 30.2 | 30.9 | +2 % | 34.4 | 35.1 | +2 % |
| advice, in Spanish | 29.4 | 30.0 | +2 % | 32.5 | 33.3 | +3 % |
| an explanation | 27.1 | 27.7 | +2 % | 32.0 | 33.0 | +3 % |

The first ones 2.7 % faster on average, and the mobile version's 3.5 %. The longer the conversation, the more: after
7381 tokens the mobile version wrote 200 at 23.6 and 23.0 tokens a second, and now at 25.3 and 25.2. The long prompt is
read in 7.75 s where it took 7.90, and in 5.9 with the mobile version, where it took 6.0; and the peak is 30 MB lower.
With both Qwens the same text at the same speed.

**Left out**, with the same bits too: parts of a product that get finer towards its end, 0.3 % less; asking for the next
values ahead of time, no less; and leaving out of a product the inner values of the FFN that are rounded to zero. In the
mobile version they are 42 % of them with one token, but only 15 % are zero in all the rows of four, and their weights
would have to lie by columns.

### The drafter, fitted to the mobile version

2026-12-27. Google trained its drafter with the other Gemma, and what it takes from Gemma is not the same here: the
word, from a table of 2 bits a value; the state that gave it; and the keys and values of two layers. So phoenix carries
what it lacks, 1.4 MB: products of a column and a row, in 8 bits, that are added to 22 of its matrices as the file is
read, 128 of them to the one that takes the word and the state, and 16 to each of the others. They are used with this
Gemma and Google's file only, and neither its memory nor the time of a guess changes.

**How they were fitted.** The mobile Gemma answered 173 requests written for this, 62,678 tokens of talk, explanations,
programs, data and tables, most in Spanish and English. None is from the exam, nor from this document. First the half of
the input matrix that takes the word, by least squares over the whole vocabulary: what Google's gets from the original
table, now from the one of 2 bits. Then all the products, by going through 148 of the answers twice, for the three
tokens that follow each one to be likelier. After the tokens of the other 25:

| | The first guess is right | The first two | The three |
|---|---|---|---|
| Google's | 49.9 % | 27.3 % | 16.5 % |
| with the half that takes the word | 58.1 % | 35.1 % | 22.4 % |
| with all the products, in 8 bits | 61.0 % | 38.1 % | 24.6 % |

Neither 134 answers more nor 300 texts read by Gemma made it better, and all its weights fitted, 11 MB, gave 61.6 %.

**When it guesses.** One guess is checked if it is likelier than 0.1, two if both together are likelier than 0.2, and
three than 0.3; with the Q4_K_M they are still 0.2, 0.35 and 0.5. A step of four tokens takes 1.3 times one here, and
there 1.4. It is 1 % more on those 25 answers.

**What it gives.** 24 requests that were not used to fit it, in turns, without and with the products: the eight of
before and 200 tokens after each, and the sixteen to copy or edit something, eight of them
[above](#few-tokens-at-once-again), and 300. The same text in all, byte for byte.

| Request | Without, tok/s | With | | Steps |
|---|---|---|---|---|
| a web page | 43.1 | 56.8 | +32 % | 92 to 68 |
| a Python class and its tests | 41.8 | 50.8 | +22 % | 97 to 78 |
| a summary, in Spanish | 35.1 | 40.5 | +15 % | 120 to 103 |
| advice, in Spanish | 33.3 | 37.2 | +12 % | 129 to 115 |
| an explanation | 33.0 | 36.3 | +10 % | 131 to 119 |
| JSON: eight capitals | 57.0 | 62.7 | +10 % | 69 to 63 |
| a Rust function and its tests | 41.9 | 45.9 | +10 % | 98 to 87 |
| a change in a file | 47.5 | 46.0 | -3 % | 75 to 67 |
| a React component with one more property | 61.9 | 75.9 | +23 % | 60 to 48 |
| a `compose.yaml` with another port | 71.5 | 83.0 | +16 % | 30 to 26 |
| a shopping list put in order | 56.7 | 65.3 | +15 % | 61 to 53 |
| a letter with another date and place, in Spanish | 75.0 | 86.0 | +15 % | 32 to 21 |
| a stylesheet in other colours | 59.1 | 67.6 | +14 % | 47 to 45 |
| a JavaScript file with a field renamed | 68.3 | 76.7 | +12 % | 46 to 39 |
| a Rust file that returns its errors | 60.9 | 67.1 | +10 % | 59 to 52 |
| a Python module with its docstrings | 59.6 | 64.6 | +8 % | 78 to 57 |
| a JSON file put into Spanish | 54.6 | 59.1 | +8 % | 70 to 63 |
| a workflow with newer versions | 59.1 | 63.6 | +8 % | 59 to 48 |
| a README with one section rewritten | 81.6 | 85.9 | +5 % | 32 to 25 |
| a function's bug mended | 51.5 | 53.2 | +3 % | 78 to 60 |
| a web page with one more link | 58.9 | 59.9 | +2 % | 78 to 68 |
| a SQL script with one more column | 88.9 | 87.3 | -2 % | 26 to 26 |
| a story with other names | 58.4 | 54.9 | -6 % | 78 to 59 |
| a Java class with a method renamed | 75.6 | 71.2 | -6 % | 44 to 40 |

The eight are 13 % faster on average, the sixteen 8 %, and all of them 10 %. The first guess after a token is right 70
times of 100 in the eight, and was 57; and 95 in the others, and was 86. Four are 2 to 6 % slower: they take no more
steps, but check more tokens in them. In the change in a file the drafter guessed once what the text would repeat, and
78 tokens were checked for 7. The rule to copy stays: on nine of the requests that it was chosen on, none of some 720
others is 1 % better.

### The attention of a few tokens

2026-12-28, for both Gemmas (`1f19149`), to the same bits. The longer a conversation, the more of each step goes into
looking back at it, and with one to four tokens that work was handed to the threads by rows and by heads of keys, of
which there are often fewer than threads, or as many and a half. Now it goes by positions, for all the rows at once, and
then by columns, in parts that come out even. Each row's queries are laid out once. And the drafter's own attention,
which kept two of the four threads busy, goes the same way.

After 7400 tokens a step of the mobile Gemma takes 8, 10, 17 and 11 % less with one, two, three and four tokens, and
each guess of the drafter 1.59 ms, where it took 2.45. With `--ram 2.9` and the drafter, `371fcc0` and now, in turns:

| | Before, tok/s | Now | | Peak, GB |
|---|---|---|---|---|
| 200 tokens after 7381 | 25.5 26.0 26.4 | 27.1 28.2 27.5 | +6 % | 2.77 to 2.77 |
| after some 3300, of code | 40.6 40.2 | 41.5 41.5 | +3 % | 2.70 to 2.70 |
| four of the eight requests | 35.4 to 61.7 | 35.2 to 61.3 | -1 % | |

**Left out**, with the same bits too: that attention on the GPU or on the matrix unit, which with so few rows are no
faster. **Not in this one**, as it changes the text: keys and values of 8 bits. The mobile Gemma
[has them since](#the-mobile-gemmas-conversation-in-int8).
### The exam

The other session's exam (`phoenix-examen`), as llama.cpp's rounds `gemma4c` and `gemma4prop` took it:
without thinking, each answer compiled and its errors given back up to three times, `--ram 3.8` and a
context of 4096. 2026-12-23 and 24, commit `7c339a1`:

| | Write | Fix | Refactor | Tools | Not reserved | Reserved | All | Peak |
|---|---|---|---|---|---|---|---|---|
| llama.cpp, `gemma4c` | 7/20 | 13/20 | 9/10 | 7/10 | 27/40 | 9/20 | 36/60 | |
| phoenix | 8/20 | 13/20 | 9/10 | 8/10 | 28/40 | 10/20 | 38/60 | 3.61 GB |

| | Python web | C | Rust | Not reserved | Reserved | All | Peak |
|---|---|---|---|---|---|---|---|
| llama.cpp, `gemma4prop` | 1/7 | 5/7 | 5/7 | 8/14 | 3/7 | 11/21 | |
| phoenix | 2/7 | 5/7 | 4/7 | 8/14 | 3/7 | 11/21 | 3.52 GB |

phoenix wins 2 tasks and loses none of the 60, wins one and loses one of the 21: 49 of 81 against
47. Greedy answers part where two tokens nearly tie, so a task here or there goes either way. Both
exams took 50 min, llama.cpp's 37, with the screen locked; llama.cpp's own peak, 393 MB, leaves out the
weights that it maps from the file.

On 2026-12-24 Gemma 4 took it again with `6a9cd8e`, after the new kernels, the reordered weights and
the team, and so did Qwen3.6-35B-A3B, whose last round was with `a2c0637`:

| | The 60 | The 21 | Peak |
|---|---|---|---|
| Gemma 4, `7c339a1` | 38 | 11 | 3.61 GB |
| Gemma 4, `6a9cd8e` | 38 | 10 | 3.43 GB |
| Qwen3.6, `a2c0637` | 45 | 15 | 3.82 GB |
| Qwen3.6, `6a9cd8e` | 45 | 14 | 3.84 GB |

One task won and three lost of 162: by chance alone, four changes split as unevenly or more six
times in ten.

Qwen3.6's answers had been the same to the letter since `2534c95`. The kernel of `5ddc449` changed 17
of them, and 37 of Gemma 4's: it adds the floats of Q4_K, Q5_K and Q6_K in another order, and Gemma 4
is nearly all of those kinds, Qwen3.6 only in its output layer and three layers' experts. Some of the
answers were asked again until they part, with the commit before it and with `5ddc449`; the exact
sums are of each kernel's own integers, with the output layer's weights and states:

| | Qwen3.6 | Gemma 4 |
|---|---|---|
| Old text with the commit before, new text with `5ddc449` | 9 of 9 | 7 of 7 |
| Scores, rms | 2.6 | 17.6 |
| The old kernel from the exact sum, rms (most) | 2e-7 (1e-6) | 1e-6 (8e-6) |
| The new kernel from the exact sum | 3e-7 (5e-6) | 3e-6 (3e-5) |
| Rounding the activations to int8, as both do, moves that sum, rms | 1e-2 | 3e-2 |
| The likeliest token's lead over the second moves, median, with `5ddc449` | 0.03 | 0.10 |
| The same, with only the last bit of each value of the embedding flipped | 0.19 | 0.10 |
| That lead where the answers part, at most | 0.08 | 0.27 |

So the kernel loses nothing that shows. The rounding to int8 turns any change of a last bit into one
of the scores, and the answers part where two or three tokens nearly tie.

On 2026-12-26 both took it again with `62f52e6`, which reads the prompts on
[the matrix unit](#reading-it-on-the-matrix-unit):

| | The 60 | The 21 | Peak |
|---|---|---|---|
| Gemma 4, `62f52e6` | 38 | 11 | 3.27 GB |
| Qwen3.6, `62f52e6` | 45 | 15 | 3.75 GB |

Five tasks won and three lost of 162 against `6a9cd8e`: by chance alone, eight changes split as
unevenly or more seven times in ten. The order of attention's sums changed more answers than the
kernel, 49 of Qwen3.6's 81 and 45 of Gemma 4's. Eight of each, the soonest to part, were asked again
until then: the commit before it writes the old text and `62f52e6` the new one, all 16 times. The
likeliest token's lead over the second moves 0.14 at the median in Qwen3.6 and 0.09 in Gemma 4, no
more than with the embedding's last bits flipped, and where the answers part it was 0.56 and 0.18 at
most.

Qwen3.6's first two rounds, from before [the limit was kept](#keeping-to---ram), passed their 3.8 GB by
20 and 40 MB.

On 2026-12-27 Google's [mobile Gemma 4](#googles-mobile-format) took it with its drafter and `--ram 2.9`,
with `b54b527`:

| | Write | Fix | Refactor | Tools | Python web | C | Rust | All | Peak |
|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M, `62f52e6` | 8/20 | 13/20 | 9/10 | 8/10 | 1/7 | 5/7 | 5/7 | 49/81 | 3.27 GB |
| mobile, `b54b527` | 8/20 | 12/20 | 8/10 | 8/10 | 0/7 | 5/7 | 5/7 | 46/81 | 2.94 GB |

It wins 7 tasks and loses 10: by chance alone, 17 changes split as unevenly or more six times in ten. It
answered the 81 in 15 minutes, and the Q4_K_M had taken 33, with an engine that had no drafter yet and read
without the GPU. The peak passed the limit by 35 MB, [as the tokenizer left behind what it was read
with](#what-loading-and-reading-leave).

On 2026-12-28 it took it again with `b2f0208`, which keeps [the conversation in
int8](#the-mobile-gemmas-conversation-in-int8):

| | Write | Fix | Refactor | Tools | Python web | C | Rust | All | Peak |
|---|---|---|---|---|---|---|---|---|---|
| mobile, `b54b527` | 8/20 | 12/20 | 8/10 | 8/10 | 0/7 | 5/7 | 5/7 | 46/81 | 2.94 GB |
| mobile, `b2f0208` | 8/20 | 13/20 | 8/10 | 8/10 | 0/7 | 5/7 | 4/7 | 46/81 | 2.72 GB |

It wins 5 tasks and loses 5, and 20 of the 81 answers are the same to the letter. It took 12.6 minutes, and 14.7 the
day before: in between the drafter was fitted to it, and it learnt to read faster.

On 2026-12-29 the Q3_K_M of Qwen3-Coder took it twice, with `--ram 2.8`: with `b2f0208`, and with `04e875b`, which keeps
[the conversation in int8](#qwen3-coders-conversation-in-int8):

| | Write | Fix | Refactor | Tools | Python web | C | Rust | All | Peak |
|---|---|---|---|---|---|---|---|---|---|
| f16, `b2f0208` | 10/20 | 11/20 | 8/10 | 10/10 | 1/7 | 7/7 | 5/7 | 52/81 | 2.75 GB |
| int8, `04e875b` | 11/20 | 11/20 | 8/10 | 10/10 | 1/7 | 6/7 | 4/7 | 51/81 | 2.74 GB |

It wins 2 tasks and loses 3, which is as even as five changes can be, and 37 of the 81 answers are the same to the
letter. Each took some 58 minutes.

The same day Qwen3.6 took it with `--ram 3.5` and [its matrices of eight bits in
six](#qwen36s-matrices-of-eight-bits-in-six), with what is now `73a073d`:

| | Write | Fix | Refactor | Tools | Python web | C | Rust | All | Peak |
|---|---|---|---|---|---|---|---|---|---|
| Q8_0, `--ram 3.8`, `62f52e6` | 13/20 | 14/20 | 9/10 | 9/10 | 5/7 | 5/7 | 5/7 | 60/81 | 3.75 GB |
| Q6_K, `--ram 3.5` | 14/20 | 14/20 | 8/10 | 9/10 | 4/7 | 6/7 | 6/7 | 61/81 | 3.49 GB |

It wins 5 tasks and loses 4, and 31 of the 81 answers are the same to the letter. It took 65 minutes, and 77 before.

### The next turn

The local layers keep 512 + 1024 + 256 positions. An answer longer than 1281 tokens past where the
next prompt stops being the same took from them the window that the next turn needs, and the whole
conversation was read again. Thinking does that every time, as the template leaves the thoughts out.
At the end of each prompt the local layers' window is copied now, 21 MB, and the next turn goes back
to it. Serving with `--ram 3.8` the long prompt and a request after it, 2026-12-24, with the screen
unlocked, two runs of each binary; the first token of the second turn:

| Second turn | Its prompt | Before | Now |
|---|---|---|---|
| after a copy of 1500 tokens, which the client keeps as another answer | 2448 | 32.2, 32.8 s | 0.4, 0.4 s |
| after thinking, 2211 tokens | 3715 | 50.6, 50.7 s | 18.0, 18.2 s |

Both binaries wrote the same texts, byte for byte, in all four turns. After thinking, the turn reads
again only the answer, which the template puts where the thoughts were. Serving peaked at 3.63 and
3.64 GB.

## Conversations in turns

A program with several users, or an agent with helpers, goes from one conversation to another, and the
model holds one. The others now wait on disk: when another prompt comes, what the model holds is written
if its conversation had already gone on once, and when a prompt goes on with one that waits, it is read
back. Two conversations in turns, the second turn of each, 2026-12-25; the first of them is lost, as
nothing said yet that it would come back:

| Model | Tokens | Read again | Brought back |
|---|---|---|---|
| Qwen3-Coder, `--ram 2.8` | 1135 | 22.6 s | 1.0 s |
| Qwen3.6, `--ram 3.5` | 1132 | 24.1 s | 2.6 s |
| Gemma 4 E4B, `--ram 3.55` | 1451 | 12.6 s | 0.3 s |

That is the time to the first word, with the 16 to 38 tokens that are new. The answers are those of a
model that reads everything: the tests ask for the same scores to the bit in the four families. On disk
a token takes 98 KB in Qwen3-Coder, 20 in Qwen3.6 and 16 in Gemma 4, and a conversation of the last two
132 and 94 MB more.

## An agent for code

[opencode](https://opencode.ai) 2.4.5, set as in [the guide](agents.md#a-program-that-exists-already), with
`--ctx 16384` and in a box without network. Three tasks, each in a session of its own: a program of four
lines should print 5 and prints -1, and it has to find the bug, fix the file and run it; to say what the
program does; and to write another one and run it. 2026-12-25, the Mac with its screen locked:

| Model | `--ram` | What it reads first | Its first answer | The first task | The other two | Peak, GB |
|---|---|---|---|---|---|---|
| Gemma 4 E4B | 3.8 | 4615 tokens | 49 s | 62 s | 8 and 8 s | 3.29 |
| Qwen3.6 | 3.5 | 5138 tokens | 125 s | 174 s | 28 and 42 s | 3.47 |
| Qwen3-Coder | 3.3 | 5197 tokens | 153 s | 228 s | 25 and 35 s | 3.18 |

All of them did the three. Most of the time goes in reading opencode's instructions and the descriptions of
its 12 tools, which is done once: the other sessions take them from the disk, or from memory, and read 19 to
29 tokens before their first answer. On the same Mac after an hour of work, which has no fan, the first
answers took 78, 195 and 187 s.

Reading slows down as the prompt grows, as each token attends to all those before it. Half way through
this one, that was 45 % of Qwen3-Coder's time, 20 % of Gemma 4's and 13 % of Qwen3.6's, of whose layers
only one in four attends.

### Reading it on the matrix unit

The Macs with Apple's processors have a unit that multiplies matrices, which only Apple's own library,
Accelerate, uses. Since `62f52e6` attention goes to it while phoenix reads: 128 queries at a time over the
same keys, which become floats 256 at a time. opencode's first request read whole, that commit and the one
before in turns, 2026-12-25, the screen locked:

| Model | `--ram` | Before, s | Now, s | | Peak, GB |
|---|---|---|---|---|---|
| Qwen3-Coder | 3.3 | 116.8 116.8 | 82.3 82.2 | 30 % less | 3.21 to 3.23 |
| Qwen3.6 | 3.5 | 102.7 103.2 | 95.9 95.8 | 7 % less | 3.39 |
| Gemma 4 E4B | 3.8 | 43.9 42.8 | 40.6 40.4 | 7 % less | 3.28 to 3.31 |

It is the time to the first answer, which for the last two is a call that they write whole, 58 and 14 tokens.
The answers are the same but for one line break of Qwen3-Coder's.

The long prompt of the sections above, with `phoenix run` and `--ctx 4096`, and then 100 tokens, or 300 with
Gemma 4 and llama.cpp b13660, in turn with it:

| Model | `--ram` | Before, s | Now, s | | Now, tok/s | Writing before, tok/s | Now |
|---|---|---|---|---|---|---|---|
| Qwen3-Coder | 2.8 | 37.9 37.7 | 30.9 31.0 | 18 % less | 74 | 9.2 9.2 | 9.2 8.9 |
| Qwen3.6 | 3.5 | 41.0 40.7 | 39.1 39.1 | 4 % less | 60 | 8.3 8.2 | 8.2 8.2 |
| Gemma 4 E4B | 3.8 | 20.5 20.6 | 18.7 19.6 | 7 % less | 124 to 130 | 16.5 16.6 | 16.7 16.6 |
| llama.cpp | | | 21.4 20.6 | | 114 to 118 | | 13.6 13.5 |

These three texts do change, at their 39th, 43rd and 64th token: the scores of the two likeliest were within
0.02, 0.04 and 0.14 of each other there, where the usual lead is 3 to 8, and now the other one wins.

The longer the conversation, the more it gains. One that fills a context of 16,384, read once by each:

| Model | `--ram` | Tokens | Before, s | Now, s | | Peak before, GB | Now |
|---|---|---|---|---|---|---|---|
| Qwen3-Coder | 3.3 | 15,654 | 810 | 412 | 49 % less | 3.10 | 3.12 |
| Qwen3.6 | 3.5 | 15,973 | 378 | 311 | 18 % less | 3.36 | 3.36 |
| Gemma 4 E4B | 3.8 | 16,011 | 203 | 148 | 27 % less | 3.47 | 3.46 |

Half way through opencode's request, attention is now 5 % of the time in Gemma 4 and in Qwen3.6. The products
with the weights are 92 % in Gemma 4, and 76 % in Qwen3.6, whose linear attention takes 10 to 14 %.

A layer's attention on its own, for 256 tokens of a prompt, 4 threads, ms:

| | After 1000 tokens | Now | After 5000 | Now |
|---|---|---|---|---|
| Qwen3-Coder | 16.5 | 6.8 | 101 | 44 |
| Qwen3.6 | 15.5 | 5.4 | 92 | 30 |
| Gemma 4, a layer that sees all | 15.1 | 5.8 | 152 | 31 |
| Gemma 4, a layer that sees 512 | 4.7 | 2.1 | 4.8 | 2.0 |

`cargo bench --bench kernels -- attention` measures it. Only a first message of some 20 tokens takes longer
than before, a tenth of a millisecond more in each layer.

**The same bits.** For the one token of writing the unit takes twice as long as the cores, so writing stays on
them; and what is written must not depend on how the text before was read, whole, in parts or a token at a
time. So both make every score and every output one sum in the values' order, with each product fused to it.
Accelerate does so in products of 25,600 terms or more, and for keys of a multiple of 64 values, as these
models' are: the 3872 sizes that phoenix may ask it for were compared one by one, on this M1 with macOS 26.
Smaller products are filled with zeros, and other keys stay on the cores. phoenix asks the library of each
Mac once, with three small attentions, and if its bits are others, or the system is older than macOS 15,
where the library cannot be kept to one thread, all the attention stays on the cores.

The cores lost little or nothing with the new order, as the next keys are now asked for in advance. With each
layer's keys out of the caches, as they are when writing, a token's attention after 5000 others went from
0.68 to 0.58 ms a layer in Qwen3-Coder, from 0.56 to 0.58 in Qwen3.6 and from 1.26 to 1.11 in Gemma 4.

**The memory.** The scores of 128 queries over a long conversation are not small, so those of four threads
take 16 MB at most in up to 65,000 tokens, more than fit in 4 GB: past 8000 fewer queries go together, and
attention is some 10 % slower at 16,000 than it would be.

The new order changes the last bits of the scores, on every ARM machine, and with them more than half of the
answers of [the exam](#the-exam), where Qwen3.6 and Gemma 4 solve as many of the 60 tasks as before and one
more of the 21.

### Reading it with every core, and the GPU

2026-12-26. phoenix read and wrote on the four fast cores of the M1. Now the four slow ones help it to read, and
so does the GPU if the weights are of Q4_K, Q6_K or BF16, as Gemma's are. The long prompt with `phoenix run` and
its defaults, before (`1c6fd03`) and now, in turns, and llama.cpp b13660's `llama-completion` with all its layers
on the GPU (`-ngl 99`); the Mac plugged in, and in use:

| Model | `--ram` | Before, s | Now, s | | Now, tok/s | Peak before, GB | Now |
|---|---|---|---|---|---|---|---|
| Gemma 4 E4B | 3.8 | 19.2 20.6 | 7.5 to 8.2, seven times | 2.5 times as fast | 296 to 323 | 3.30 to 3.34 | 3.32 to 3.34 |
| llama.cpp | | | 7.5 7.5 8.2 | | 295 to 322 | | |
| Qwen3-Coder | 2.8 | 32.4 | 26.9 | 17 % less | 85 | 2.63 | 2.65 |
| Qwen3.6 | 3.5 | 39.9 | 35.2 | 12 % less | 66 | 3.36 | 3.37 |

The slow cores alone take Gemma 4 from 18.8 to 15.7 s. The first time that a new phoenix reads, its programs for
the GPU are made meanwhile, and Gemma 4 took 8.5 s. After the prompt llama.cpp writes 17.3 tokens a second there;
phoenix, on the CPU, 16.5, or 28 with its drafter.

[opencode](#an-agent-for-code) again, with three tasks like those, asked for in Spanish:

| Model | `--ram` | Its first answer, the day before | Now | The first task | Now | The other two | Now | Peak, GB |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 E4B | 3.8 | 49 s | 20 s | 62 s | 38 s | 8 and 8 s | 7 and 5 s | 3.41 |
| Qwen3.6 | 3.5 | 125 s | 96 s | 174 s | 159 s | 28 and 42 s | 30 and 37 s | 3.47 |
| Qwen3-Coder | 3.3 | 153 s | 85 s | 228 s | 166 s | 25 and 35 s | 64 and 52 s | 3.22 |

All of them did the three. Asked only what the program does, Qwen3-Coder also corrected it, hence its longer second
task. The day before, attention was not yet on the matrix unit either.

The GPU takes 48 rows at a time and has no part in fewer, so the shortest requests gain from the slow cores only.
Of the eight of [the drafter's section](#with-its-drafter), the one of 290 tokens was read at 117 tokens a second
and now at 281; the other seven, of 32 to 46, at 96 to 112 and now at 124 to 137.

**What each one makes.** A block of 256 rows of Gemma's FFN, with 20,480 weight rows of 2560 values: the GPU 660
GMAC/s, the eight cores 460, and both at once 980. The GPU takes the first weight rows and the CPU the rest, in the
same memory, and what each made of the products before says how many, so that they end together. The GPU's cache
holds 48 rows of activations. With 1024 of them at once, as in attention's products, it loaded them again for
every weight row, and both made 480 to 530; 48 at a time, 840 to 980.

**The same bits.** What Q4_K and Q6_K add for each 32 values is a whole number below 2^24, scale by code by
activation, which floats add exactly in any order. The rest goes in the CPU's order, each step rounded as there.
For BF16 the GPU keeps the CPU's sixteen sums. How the values lie in the matrix unit's registers is not in Apple's
documents, so before phoenix uses a program it compares it with the CPU on random numbers: if a bit is not the same,
if there is no answer in two seconds or there is no GPU, the CPU makes everything. `phoenix doctor` says whether it
helps. The texts of the three models after the long prompt and of Gemma 4 after the eight short ones are the same as
before, byte for byte.

**The memory** is the same too, as both work on the same pages. New pages for each output took the system 2 to 3 ms
to show to the GPU; now they go from one product to the next.

**Not on the GPU:** writing, which waits for the memory that both share; the experts, which come from the disk; and
Q8_0, Q2_K and the other kinds, so the two Qwens gained from the slow cores only. Since 2026-12-29 what was Q8_0 in
Qwen3.6 [is Q6_K](#qwen36s-matrices-of-eight-bits-in-six), and the GPU has its part in it.

### The mobile Gemma, whole rows at a time

2026-12-28 (`badeb4d`, `9dfa214`). To read a prompt, five of every six products of the mobile Gemma are those of its
FFNs, 78.6 million a token and layer. The GPU and the CPU shared each of an FFN's three matrices by weight rows, and
waited for each other after each one; in between the CPU alone made gate's GELU, its product by up's and their rounding,
over 10,240 floats a token.

- **Rows of text, and not of weights.** From 80 tokens on, each takes its own tokens through all of the FFN: a few
  weight rows of gate and up at a time, then the GELU, the product and the rounding to int8 while they are at hand, and
  then down. There is one wait and not three, and what lies between the matrices is int8 and not floats. gate's output
  takes 256 values at most, so the GPU's GELU is a table that the CPU makes, and the bits are the CPU's.
- **Weights unpacked once.** The CPU's kernel took both halves of each byte apart again for every four tokens. From 24
  tokens on it does so once for up to 128: 16 to 19 % faster with so many, and 1 to 7 % with 24. With fewer it was
  slower, so they go on as before.

With `--ram 2.9`, in turns, the Mac on battery; every text is the same, byte for byte:

| The prompt | Before (`1f19149`), s | Whole rows | And unpacked once | | Peak, GB |
|---|---|---|---|---|---|
| 2431 tokens | 5.85 5.96 5.92 5.90 | 5.14 5.16 5.35 5.31 | 4.96 5.06 5.08 5.16 | 14 % less | 2.68 to 2.69 |
| 7381 tokens | 20.0 | | 17.4 | 13 % less | 2.77 to 2.79 |
| 16,011 tokens, `--ram 3.1` | 50.0 | | 44.8 | 11 % less | 2.91 to 2.93 |
| seventeen of 222 to 488 | 0.64 to 1.25 | | 0.57 to 1.07 | 3 to 23 % less, 13 on average | the same |
| four of 32 to 46 | 0.18 to 0.23 | | 0.17 to 0.21 | 6 to 9 % less | the same |

That is 480 tokens a second for the long prompt. Both Qwens and the Q4_K_M, which have no such weights, read as before.

**One tile** of 48 tokens takes the GPU 6.4 ms and two 8.9, so the time of one says little about several, and phoenix
learns the GPU's speed from two on.

**Left out**, with the same bits too: giving part of the CPU's products to the matrix unit, which was no faster.

### The mobile Gemma's conversation in int8

2026-12-28 (`b2f0208`). 24 of the 42 layers keep a key and a value of every token of a conversation, or of the last
ones, and each new token looks back at them: after 7400 tokens, in a sixth of its time. They were f16. The mobile
Gemma's are int8 now, a scale for each head at each position, and so are its queries; and a query's weights, by the
values' scales, are whole numbers of up to 14 bits.

**It changes the text**, as any rounding does. Its guess of thirteen texts, as answers to a request for them: 4304
tokens, a quarter of them after a conversation of 14,700. The mean of -ln p, less is better, against f16; how far the
probabilities move from f16's; and how often the likeliest token is f16's:

| | -ln p | KL | The same token |
|---|---|---|---|
| f16, the keys rounded to 14 bits, which loses nothing | +0.002 ± 0.006 | 0.023 | 95.2 % |
| **int8, a scale for each row** | -0.004 ± 0.005 | 0.021 | 95.2 % |
| int8, with the fixed scales of Google's file | +0.009 ± 0.005 | 0.024 | 95.3 % |

So it moves the answers no more than those 14 bits do. In [the exam](#the-exam) it does 46 of the 81 tasks, as many as
with f16: five won and five lost.

**What it gives.** With the drafter, the engine before (`e378883`) and this one, in turns:

| | Before | Now | |
|---|---|---|---|
| reading 7381 tokens, `--ram 2.9` | 16.5 16.6 s | 15.9 15.8 s | 4 % less |
| writing 200 after them | 27.7 27.1 tok/s | 31.5 31.2 tok/s | +14 % |
| the peak | 2.79 GB | 2.69 GB | |
| reading 16,011, `--ram 3.1` | 44.4 44.4 s | 41.4 42.7 s | 5 % less |
| the peak | 2.93 GB | 2.77 GB | |

The two write other texts, and the drafter guesses more in one than in the other, so a step of the same tokens says
it better. In ms, the mean of two medians of 12 steps, the engines in turns:

| Tokens in the step | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| after 1000, before | 41.1 | 42.0 | 43.1 | 45.2 |
| now | 40.6 | 41.3 | 42.5 | 44.1 |
| after 7400, before | 47.3 | 50.0 | 53.6 | 58.3 |
| now | 44.7 | 46.2 | 48.4 | 51.4 |
| after 16,000, before | 54.4 | 58.1 | 64.4 | 71.3 |
| now | 49.4 | 51.9 | 55.2 | 58.6 |

And what fits, as `phoenix doctor` says it:

| `--ctx` | The least `--ram` with the drafter, before | Now |
|---|---|---|
| 4096 | 2.82 GB | 2.74 GB |
| 8192 | 2.89 GB | 2.77 GB |
| 16,384 | 3.02 GB | 2.84 GB |
| 32,768 | 3.29 GB | 2.98 GB |

With `--ram 2.9` the longest conversation was of 8900 tokens with the drafter and 14,000 without, and now of 23,500
and 33,700. With 23,242 tokens in it and `--ctx 23500` the peak was 2.83 GB, and it wrote at 22 tokens a second.

**The same bits everywhere.** A query by a key adds up to 8.3 million at most, and a query's weights to 132,000, which by
127 is under 2^24: every sum is a whole number that a float holds, so Apple's matrix unit, NEON and plain code add them
in any order. The weights go in two parts of 7 bits, and a part that is zero over 64 positions, as most are in a long
conversation, is left out. The scale of a value is kept next to the key of its position, which is read before.

### Qwen3-Coder's conversation in int8

2026-12-29 (`04e875b`). The same for the model that gains the most by it: its 48 layers all keep the whole
conversation, 98 KB a token in f16, 1.6 GB of 16,384 tokens. In int8 it is 52, and the experts have the rest.

**What stands out.** Kept just as the mobile Gemma's, it did lose something. In Qwen3-Coder's keys a dimension or
two, others in each layer, are far from the rest: in the fourth, of 114 where the median is of 0.7. As the largest
sets the step of a key, the other 126 were left with few steps. But the norms of the queries and of the keys already
multiply each dimension by a weight. Now those of the keys are divided, and those of the queries multiplied, by the
square root of their ratio, the same in the two dimensions that a position turns together: the product of a query and
a key stays, and costs nothing more. Ten texts, 8000 tokens, as above:

| | -ln p | KL | The same token |
|---|---|---|---|
| f16, the keys rounded to 14 bits, which loses nothing | -0.001 ± 0.002 | 0.004 | 97.4 % |
| int8, as the mobile Gemma's | +0.006 ± 0.003 | 0.012 | 95.9 % |
| **int8, what stands out shared** | -0.001 ± 0.002 | 0.006 | 96.4 % |

**It changes the text**, but not the marks beyond what chance does. In [the exam](#the-exam) it does 51 of the 81
tasks, and with f16 it does 52: two won and three lost.

**What it gives.** With the Q2_K and `--ctx 16384`, the engine before (`b2f0208`) and this one, in turns:

| `--ram 3.5` | Before | Now | |
|---|---|---|---|
| experts a layer in memory | 11 | 20 | |
| reading 7233 tokens | 102.7 105.0 s | 106.1 105.7 s | |
| writing 120 after them | 8.9 8.9 tok/s | 10.3 10.4 tok/s | +16 % |
| the peak | 3.47 GB | 3.48 GB | |

And the least `--ram`, as `phoenix doctor` says it:

| `--ctx` | Q2_K, before | Now | Q3_K_M, before | Now |
|---|---|---|---|---|
| 4096 | 2.02 GB | 1.83 GB | 2.33 GB | 2.14 GB |
| 8192 | 2.43 GB | 2.05 GB | 2.73 GB | 2.36 GB |
| 16,384 | 3.23 GB | 2.48 GB | 3.54 GB | 2.78 GB |
| 32,768 | 4.84 GB | 3.33 GB | 5.15 GB | 3.64 GB |

With 15,654 tokens in it, `--ctx 32768` and `--ram 3.5` the peak was 3.42 GB, and it wrote at 6.5 tokens a second.

**The other models**, Qwen3.6 and the Q4_K_M of Gemma 4, keep f16, and their text. Each would need
[the exam](#the-exam).

### Qwen3.6's matrices of eight bits, in six

2026-12-29 (`73a073d`). Unsloth's UD-Q3_K_M of Qwen3.6-35B-A3B keeps in Q8_0 what every token goes through: the
matrices of attention and of linear attention, and the shared expert's. They are 1493 MB of the 2.0 GB that stay in
memory, next to experts of three and four bits that wait on the disk. As Q6_K they are 1153 MB, and the other 340 hold
six more experts a layer. So a model with experts takes them that way when it is loaded: nothing to download or to
import again. The routers, which choose the experts, have values of 16 bits that the file writes in 32. They are now
kept in 16, with the same results: 42 MB less, and one expert more (`d58c653`).

**The rounding.** ggml looks for the scale of every 16 values among nineteen, close to one another: with them the
value farthest from zero takes from 31.1 to 32.9 of the 32 steps. Five farther apart do better, those that give it 28,
29, 30, 31 and 32: they leave an error of 1.7 to 1.9 %, 6 % less than ggml's. It is plain Rust, and gives the same
bytes on every machine. Ten texts, 8000 tokens, against Q8_0; the errors, from one text to another:

| | -ln p | KL | The same token |
|---|---|---|---|
| Q8_0, the last bit of its scales changed at random, which loses nothing | +0.017 ± 0.012 | 0.021 | 95.3 % |
| Q6_K, as ggml rounds | -0.030 ± 0.014 | 0.030 | 93.8 % |
| **Q6_K, with those five scales** | -0.036 ± 0.015 | 0.027 | 94.2 % |

Qwen3.6 moves with any change, as its linear attention carries it from one token to the next and the experts are
chosen by it: the first row is what that alone does. Six bits move it little more, and to no worse.

**It changes the text**, but not the marks beyond what chance does. In [the exam](#the-exam) it does 61 of the 81
tasks, and with Q8_0 it did 60: five won and four lost.

**What it gives**, with `--ram 3.5` and `--ctx 4096`:

| | Q8_0 | Q6_K, and the routers in 16 bits |
|---|---|---|
| experts a layer in memory | 16 | 23 |
| writing, four texts in both orders | 7.1 to 8.8 tok/s | 8.1 to 9.9 tok/s, 15 % more on average |
| reading requests of some 300 tokens, now with the GPU | 5.4 to 6.4 s | 4.5 to 5.3 s |
| the least `--ram` | 3.03 GB | 2.65 GB |
| the longest `--ctx` | 26,800 | 45,200 |
| loading | 1.0 s | 2.3 to 2.9 s |

One of 45,106 tokens, with `--ctx 45200`: it read them in 18 minutes, answered at 6.1 tokens a second, and the peak was
3.41 GB.

### What comes next, with more to go by

2026-12-29 (`be92148`). [The experts of the next layer](#reading-ahead) were guessed with the state that comes into a
layer, without what this layer's own experts were about to add. Now, while the disk reads what the layer lacks, the
expert that all share and those in memory are computed first. The guess is made with what they add, and with what the
last guesses of that layer lacked, on average. If the layer lacks nothing it is made at once, as before, so that the
disk does not wait.

| | Qwen3.6, `--ram 3.5` | Qwen3-Coder Q2_K, `--ram 2.8` |
|---|---|---|
| right, of the 8 guessed | 74.5 %, now 81.3 % | 82.4 %, now 88.3 % |
| read from the disk a token | 237 MB, now 220 | 254 MB, now 239 |
| writing | 3.3 % faster, five texts from 0.2 to 5.2 | 1.9 % faster, four texts from 0.7 to 3.0 |

The same text. A run of 100 tokens takes 5 % more or less from one time to the next, more than what is looked for. So
one engine goes from the old way to the new and back every ten tokens, and runs again with the turns swapped: each
token is timed both ways.

Tried and left out: guessing always after the experts in memory; two layers ahead; twice for a layer; 6, 7, 10 or 12
instead of 8, or only the likelier ones; and what a guess lacked with other weights for the older ones.

### A single row, in registers

2026-12-29 (`21022c5`). To write, an expert multiplies its weights by a single row of activations. For IQ3_XXS and
IQ4_XS, the kinds of Qwen3.6's experts, the kernel unpacked a block of weights in memory and read it back, which took
longer than the products of one row. On ARM they have now a kernel for that row, in which the codes go from the block
to the product in registers. With four threads, and the same bits:

| GMAC/s, one row | Before | Now |
|---|---|---|
| IQ3_XXS | 35 | 58 |
| IQ4_XS | 66 | 104 |

Qwen3.6 writes 5.4 % faster on average with `--ram 3.5`, five texts from 3.1 to 8.6, each token timed both ways: 107
ms instead of 113. To compute one takes 15 ms less, and it waits 9 more for the disk.

Tried and left out: threads that stay awake from one product to the next (0.2 % faster, within the noise), and two
more experts a layer in the memory that reading a prompt needs and writing does not (3 % less to read, no faster).

### Qwen3.6, all together

2026-12-29. The engine before these four changes (`b2f0208`) and after them (`21022c5`), in turns, with `--ram 3.5`:
100 tokens of five requests, and 120 after a long one with `--ctx 16384`. The Mac was locked, and its moving
wallpaper took part of a core from both.

| ms a token | Before | Now | |
|---|---|---|---|
| a story | 146 | 109 | 34 % faster |
| a change in a method | 151 | 114 | 33 % |
| a component of React | 149 | 118 | 26 % |
| a question in Spanish | 121 | 97 | 24 % |
| JSON | 124 | 106 | 17 % |
| **the five** | 138, 7.2 tok/s | 109, 9.2 tok/s | 27 % |
| after 7376 tokens | 129, 7.8 tok/s | 106, 9.4 tok/s | 21 % |
| reading those 7376 tokens | 124 s | 94 s | 25 % less time |

The peak was 3.32 GB, and 3.43 after the long one. **With `--ram 2.8`**, which it did not fit in, it writes the five
at 7.2 to 8.6 tokens a second, as before with 3.5, and the peak is 2.64 GB.

Qwen3-Coder has now the routers, the guesses and [its conversation in int8](#qwen3-coders-conversation-in-int8). With
the Q2_K and `--ram 2.8` it writes five such requests 2.6 % faster, at 13.2 tokens a second instead of 12.8.

### Copying passages, again

2026-12-29 (`642129c`). When the last tokens are already in the text, what followed them there [is checked in one
step](#guessing-what-follows). **Qwen3.6** was left out of that: each token changes the memory of 30 of its 40 layers,
and a wrong guess could not be taken back. Now the first token of a step, which is sure, goes into that memory, and the
guesses into a copy of it that is thrown away, of one head at a time: 64 KB, which stay in the processor's cache. What
went into the layers for each guess is kept, 1.2 MB, and the next step begins by doing again, on the memory itself,
those that were right. They are the same operations in the same order, so the text is the same.

200 tokens of twelve requests with `--ram 3.5`, against the engine before (`21022c5`), in turns and with the Mac locked,
as above:

| ms a token | Before | Now | |
|---|---|---|---|
| rename a struct in a file of Rust | 123 | 71 | 73 % faster |
| one more column in an SQL script | 123 | 76 | 61 % |
| a check more in a class of Python | 115 | 75 | 54 % |
| rename a method in that class | 119 | 78 | 52 % |
| one more link in a web page | 124 | 83 | 50 % |
| changes as blocks to search and replace | 121 | 89 | 35 % |
| two changes in a class of Java | 117 | 103 | 13 % |
| one more column in a table | 116 | 116 | none |
| **the eight** | 120, 8.4 tok/s | 86, 11.6 tok/s | 38 % |
| the four that copy nothing | 95 | 94 | under 1 % |

The peak goes from 3.34 to 3.39 GB: some experts leave while there may be guesses, and come back to read.

**When it guesses.** In the Qwens a guess costs from 0.5 to 0.65 of a token, as each asks for its own experts from the
disk. With 31 answers of each written down, every rule could be tried on them: 4 guesses after 16 tokens that repeat,
the one until now, would make Qwen3.6 17 % faster on average, and 9 % slower at worst; one after 12, and one more for
each token beyond, 20 % and half a point. For Qwen3-Coder it is much the same: 24 % instead of 23, and no difference in
six requests timed, one of them 5 % slower and another 7 % faster. Rules that learn from their misses were no better,
nor 15 or 47 at once.

A model without experts pays less: in Gemma 4 the first guess costs a tenth of a token, and three, half of one. Without
its drafter it guesses now as soon as 2 tokens repeat. 200 tokens of fourteen requests with `--ram 3.8`, in turns too,
and the same text:

| tokens a second | Before | Now | |
|---|---|---|---|
| seven of those edits, and a component of React | 30 | 40 | 34 % faster |
| JSON, and a function of Rust | 18.4 | 21.7 | 18 % |
| four answers in prose | 18.4 | 18.9 | 2 %, within the noise |

**Left out**: to take up a copy again near where it broke, before 12 tokens repeat, which gives 1 or 2 % for its
trouble; a higher priority for the threads, which changes nothing; and to score the vocabulary in two passes, one with
2 bits a weight to tell which tokens may win and another, whole, for those. In 800 steps of Qwen3.6 the winner was
always near the top of the first pass, but nothing guarantees it, so the text could change.

### What Gemma said before a call

2026-12-30 (`5b3ac7c`). A model often says what it is about to do and calls a tool in the same turn. The template that
Google publishes for Gemma 4, and llama.cpp uses too, writes the call, then what the tool answered, and then the text:
the last thing that Gemma reads is that it is about to do what it has just done. Now the template gets the text as a
message of its own, before the calls, and joins both in one turn: the order in which Gemma wrote them, which [others
have asked Google for](https://huggingface.co/google/gemma-4-31B-it/discussions/115).

Gemma 4 E4B worked twice on ten programming tasks with `--ram 3.8`, with the instructions and six of the tools of
[opencode](#an-agent-for-code) 2.4.5. The files were in memory, and the tests said that they passed after any change.
Then the engine before and this one were asked for the turn after each text with a call that went well, once at
temperature 0 and once at the default one:

| It makes the same call again | Before | Now |
|---|---|---|
| after `edit` | 12 of 18 | none |
| after `shell`, which ran the tests | 9 of 18 | none |
| after `read` | 2 of 2 | none |
| after `write` | none of 2 | none |
| **all** | 23 of 40 | none |

With thinking on, the template did not even open Gemma's turn again after such a message. Of the same 20 turns, at
temperature 0, it repeated the call in 5, and now in none.

opencode itself, on tasks whose tests did run, is where it was seen: Gemma repeated 8 of the 15 calls that came after a
text and went well. Now, in 80 such tasks, it repeated 1 of 236: it ran the tests a second time.

It also reads less, as what it wrote stays as it was and only what the tool answered is new. In twelve smaller tasks,
three times each, it read 3,807 tokens in 133 turns, and 8,390 before. There it said only a short sentence before each
call, and repeated none, before or now.

Conversations without a text and a call in the same message are written as before. The Qwens' templates put the text
first already.

### The calls that were read again

2026-12-30 (`a181e18`). Gemma often ends what it says before a call with the mark that closes a thought, `<channel|>`,
though it opened none, and at times with a blank line. Its template writes neither, so there the next prompt parted from
what phoenix held, and the whole call was read again: in those 80 tasks, 360 tokens after a text with an `edit` and 381
after one with a `write`, on average. That was a third of all that it read, and 3 to 5 % of the time. Now phoenix goes
back to the end of the text when the call begins, as it does from a wrong guess, and Gemma writes the call there.

The ten tasks of the section above, twice, with the engine before and this one:

| | Before | Now |
|---|---|---|
| Turns that read again something of the one before | 15 of 83 | 2 |
| Tokens read again | 1,185 | 133 |
| All that was read | 8,956 | 7,917 |

The ten at temperature 0 were the same, word for word. In the two turns that are left Gemma had written `<div>` as one
token of its vocabulary; its tokenizer reads three there, and so does llama.cpp's. To read a call of 372 tokens again
took 1.4 s: the next turn begins after 0.2 s, and not 1.6.

The calls are as good. From the 13 places where Gemma had written one of the two, each call was drawn four times with it
and four without, at the default temperature: 42 of the 52 were the same. With it 51 were good, and without it all: an
`edit` found its text once and changed it, and neither that nor a `write` lost a function of the file.

The Qwens hardly need it. In five of those tasks Qwen3.6 read nothing again in 45 turns, and Qwen3-Coder some 22 tokens
in 5 of 41, as it wrote one line break before a call where its template writes two.

### What it costs to follow a schema

110 tokens of a recipe as JSON, asked for in words and then with a schema too, in turns:

| Model | In words, tok/s | With the schema |
|---|---|---|
| Qwen3-Coder, `--ram 2.8` | 9.3 9.5 | 9.2 9.4 |
| Qwen3.6, `--ram 3.5` | 6.4 6.1 | 6.3 6.1 |
| Gemma 4 E4B, `--ram 3.6` | 13.0 13.6 | 13.7 13.9 |

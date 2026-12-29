<p align="center">
  <img src="docs/logo.svg" width="200" alt="">
</p>

<h1 align="center">phoenix</h1>

<p align="center">
  <b>Large language models in 4 GB of memory, on the CPU.</b><br>
  One program, in Rust. It chats, and it serves OpenAI's and Anthropic's APIs with keys that you make.
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#models">Models</a> ·
  <a href="#use-it-in-opencode-or-another-agent">API key for opencode and other agents</a> ·
  <a href="#the-server">Server</a> ·
  <a href="#speed">Speed</a> ·
  <a href="docs/roadmap.md">Roadmap</a>
</p>

phoenix runs a mixture-of-experts model of 30 billion parameters in under 2.8 GB of memory. The dense
weights stay in memory and the experts come from the disk as each token needs them, through a cache
that computes what it holds while it reads what it lacks, and what comes next. When it repeats a
passage, as in an edit of code, it checks many tokens in one step.

| Model | On the disk | Memory | Reads, tokens a second | Writes, tokens a second |
|---|---|---|---|---|
| Qwen3-Coder-30B-A3B, Q2_K | 11.3 GB | 2.8 GB | 85 | 7 to 14 |
| Qwen3.6-35B-A3B, Q3_K_M | 16.6 GB | 3.5 GB | 79 | 8 to 12 |
| the same, in less memory | 16.6 GB | 2.8 GB | | 7 to 9 |
| Gemma 4 E4B, Q4_K_M | 5.0 GB | 3.6 GB | 300 to 320 | 18 to 23 |
| the same, with [its drafter](#a-drafter-for-gemma-4) | 5.2 GB | 3.7 GB | 300 to 320 | 28 to 44 |
| Gemma 4 E4B, [mobile](#gemma-4-in-29-gb), with the drafter | 3.2 GB | 2.9 GB | 390 to 480 | 36 to 61 |

Measured on a Mac M1 with 8 GB. It writes with the four fast cores of the CPU; to read a prompt the slow ones
help, and Gemma 4 and Qwen3.6 have the GPU too: [how, and when](docs/benchmark.md). An edit, which repeats most
of a text, goes [faster than that](docs/benchmark.md#copying-passages-again): 12 tokens a second in Qwen3.6,
and 40 in Gemma 4 without its drafter. The memory is the limit given to the whole program, and it keeps to it.

It is on its way to be all of [colibri](https://github.com/JustVugg/colibri) in Rust: see the
[roadmap](docs/roadmap.md), in Spanish. It needs neither colibri, nor Python, nor a graphics card.

## Install

1. Get [Rust](https://rustup.rs), 1.98 or later, and what it links programs with: on a Mac,
   `xcode-select --install`; on Debian or Ubuntu, `sudo apt install build-essential`; on Windows, the C++ build
   tools that Rust's installer offers.
2. Install phoenix. It takes a minute or two:

   ```sh
   cargo install --locked --git https://github.com/tesleAme02/phoenix
   ```

3. Download [a model](#models), prepare it once, and talk with it. With Gemma 4, the fastest:

   ```sh
   curl -LO https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf
   phoenix import gemma-4-E4B-it-Q4_K_M.gguf gemma    # into the directory gemma; then the GGUF can be deleted
   phoenix chat gemma --ram 3.8                       # :q leaves
   ```

`--ram` is the memory for the whole program, in GB; without it, phoenix uses what is free. `phoenix doctor gemma`
says whether this machine can run a model, and `phoenix help` lists the options. The same `cargo install` brings a
newer phoenix, and `cargo uninstall phoenix` removes it.

## Models

These have been used and measured:

| Model | The file to download | Size | `--ram` | Good for |
|---|---|---|---|---|
| Gemma 4 E4B | [gemma-4-E4B-it-Q4_K_M.gguf](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) | 5.0 GB | 3.8 | talking, and quick tasks |
| Gemma 4 E4B, mobile | [a folder](#gemma-4-in-29-gb) | 3.5 GB | 2.9 | the same, faster and in less memory |
| Qwen3.6-35B-A3B | [Qwen3.6-35B-A3B-UD-Q3_K_M.gguf](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | 16.6 GB | 3.5 | hard tasks, and agents: it solves more than Gemma 4 |
| Qwen3-Coder-30B-A3B | [Qwen3-Coder-30B-A3B-Instruct-Q2_K.gguf](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF) | 11.3 GB | 2.8 | code, in the least memory |

Other models of these families work too, from a GGUF in one file or in parts, with weights in any of ggml's
formats from 1 to 8 bits (`Q`, `IQ`, `TQ`, `MXFP4`, `NVFP4`) or in floats:

| Models | GGUF architecture | |
|---|---|---|
| Qwen3-Coder, Qwen3 with experts | `qwen3moe` | used and measured |
| Qwen3 | `qwen3` | used: Qwen3-0.6B |
| Qwen3.5 and Qwen3.6 | `qwen35` | used: Qwen3.5-0.8B; text only |
| Qwen3.5 and Qwen3.6 with experts | `qwen35moe` | used and measured: Qwen3.6-35B-A3B; text only |
| Gemma 4 | `gemma4` | used and measured: gemma-4-E4B-it, also as Google's mobile folder; text only |

Only the experts come from the disk, and the embedding when a model has an output of its own, as
Gemma 4's embedding of each token for every layer: a token reads its row. All the rest stays in
memory, in models without experts too. Other families are still to come, and `phoenix import` says so.

### Gemma 4 in 2.9 GB

Google also trained gemma-4-E4B-it for phones: whole numbers of 4 bits, and of 2 in its vocabulary. phoenix takes
[that folder](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers) as it is, without a GGUF:

```sh
mkdir gemma-hf
for f in config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors; do
  curl -Lo gemma-hf/$f https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers/resolve/main/$f
done
phoenix import gemma-hf gemma-mobile    # then the folder gemma-hf can be deleted
phoenix chat gemma-mobile --ram 2.9
```

It writes 1.3 times as fast as the Q4_K_M, reads 1.5 times as fast, and takes 0.6 GB less. It is another
model, and its answers are others: of the 81 tasks of [the exam](docs/benchmark.md#the-exam) it did 46 and the
Q4_K_M 49, which may be chance. It is for conversations: it continues a plain text worse. And it keeps
[the conversation in int8](docs/benchmark.md#the-mobile-gemmas-conversation-in-int8), in half the memory: with those
2.9 GB and the drafter, one of 23,000 tokens fits.

### A drafter for Gemma 4

Google publishes with gemma-4-E4B-it a small model that guesses what it will write next. phoenix checks up
to three guesses in the step of one token, or many more where a passage repeats, and keeps those that Gemma
would have written: **the same text, 1.5 to 2.4 times as fast**. Leave
[its file](https://huggingface.co/google/gemma-4-E4B-it-assistant), of 159 MB, in a directory `drafter` inside the
model's:

```sh
mkdir gemma/drafter
curl -Lo gemma/drafter/model.safetensors https://huggingface.co/google/gemma-4-E4B-it-assistant/resolve/main/model.safetensors
```

There is nothing to set. The mobile Gemma 4 takes the same file: phoenix brings
[what it lacks](docs/benchmark.md#the-drafter-fitted-to-the-mobile-version) to guess after that one. It takes 85 MB of
`--ram`; if they do not fit, phoenix works without it, and says how much is missing.

## Use it in opencode or another agent

An agent asks for an address, a key and the name of a model:

1. **Make a key**, with a name that says who will use it. It is shown only this once: copy it.

   ```sh
   phoenix key new opencode
   ```

2. **Serve the model**, and leave it open. `--name` is what the agent will call it, and `--ctx` how many tokens a
   conversation may have.

   ```sh
   phoenix serve gemma --name local --ctx 16384 --ram 3.8
   ```

3. **Tell the agent.** For [opencode](https://opencode.ai), write this in the file
   `~/.config/opencode/opencode.json`, and make it if it is not there, with your key in the place of
   `sk-phoenix-...`:

   ```json
   {
     "$schema": "https://opencode.ai/config.json",
     "model": "phoenix/local",
     "providers": {
       "phoenix": {
         "package": "@opencode/ai/providers/openai-compatible",
         "settings": {
           "baseURL": "http://127.0.0.1:8000/v1",
           "apiKey": "sk-phoenix-..."
         },
         "models": {
           "local": {"limit": {"context": 16384, "output": 4096}}
         }
       }
     }
   }
   ```

   Now `opencode`, in the folder of your project, works with your model.

**Any other agent or program** has the same three things in its settings, under "OpenAI compatible" or "custom
provider", or takes them from the environment:

| | With OpenAI's API | With Anthropic's API |
|---|---|---|
| Address | `OPENAI_BASE_URL=http://127.0.0.1:8000/v1` | `ANTHROPIC_BASE_URL=http://127.0.0.1:8000` |
| Key | `OPENAI_API_KEY=sk-phoenix-...` | `ANTHROPIC_API_KEY=sk-phoenix-...` |
| Model | `local` | `local` |

- **The first answer takes a while**, as an agent starts with some 5000 tokens of instructions: on a Mac M1, 20
  seconds with Gemma 4 and a minute and a half with the others. The next ones take seconds.
- **A `--ctx` of 16384 fits** in the 2.8 GB of Qwen3-Coder and in the 3.5 of Qwen3.6.
- **From the first key on, every request needs one**, from this machine too. `phoenix key list` shows their names,
  and `phoenix key revoke opencode` takes one back at once.

**[The guide to the keys](docs/api-keys.md)** has examples to copy, how to use the server from [another
machine](docs/api-keys.md#from-another-machine) or [from the internet](docs/api-keys.md#from-the-internet), and what
each refusal means. **[The guide for agents](docs/agents.md)** has a chatbot and an agent in a few lines each, how
long a conversation may be with each model, and how not to make it wait.

## The server

| Path | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's, with tools and streaming |
| `POST /v1/responses` | OpenAI's newer one, with the whole conversation in `input`: it keeps no responses |
| `POST /v1/completions` | text as it is |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic's, with tools and streaming |
| `GET /v1/models`, `/health` | the model's name; whether the server works |

It answers one request at a time and eight more wait. The next turn of a conversation reads only what is
new, also when several take turns: those that wait are kept on disk, up to 4 GB of them or a tenth of
what is free (`--saved GB`, 0 for none), in private files that go away with the program. Models that
think do it when `enable_thinking`, `reasoning_effort` (`reasoning.effort` in responses) or Anthropic's
`thinking` asks for it, for `reasoning_budget` tokens at most (`budget_tokens` in Anthropic's), and it
comes apart from the answer.

What a program asks of an answer is kept, not only suggested to the model: with `response_format`
(`text.format` in responses, `output_config.format` in Anthropic's) it can only write JSON that follows
the schema, and with `tools` only calls to one of them, with the arguments that it takes; `tool_choice`
makes it call, or not. Of a schema, it keeps the types, the fields and which are required, `enum`,
`const`, `anyOf`, `$ref`, lengths and numbers of items; not patterns, formats or the range of a number.
Images, log probabilities and the tools that run at those companies, as their web search, get an error
that says so.

The libraries for Python of both companies have been tried, with tools, schemas and streaming, and opencode 2.4.5.

### Behind colibri's server

colibri can still run phoenix as its engine: `COLI_ENGINE=target/release/phoenix c/coli serve
--model model`.

## Where it runs

| | |
|---|---|
| macOS, ARM | what it is developed and measured on |
| Linux, ARM | the tests pass; the 30B model ran in a 3.8 GB virtual machine |
| Linux, x86 with AVX2 | the tests pass; nobody has run a real model yet |
| Windows, x86 with AVX2 | the tests pass; nobody has run a real model yet |

x86 processors need AVX2 and FMA (Intel since 2013, AMD since 2015). For older ones, build with
`RUSTFLAGS="-Ctarget-cpu=x86-64-v2"`: it works, many times slower.

## Speed

- **Against colibri's C engine**, with Qwen3-Coder and as many experts in memory, it read a long prompt
  3.4 times as fast and wrote 2.1 to 2.5 times as fast. It has become faster since.
- **Against llama.cpp**, with Gemma 4: on the GPU both read a long prompt in about the same time, 8 seconds
  for 2431 tokens. On the CPU alone, with about the same memory, phoenix read it in 9 % less time and wrote 23 %
  faster after it, neither of them with a drafter. Of 60 programming tasks it solves 38, and llama.cpp 36.

Measurements, method and limits: [docs/benchmark.md](docs/benchmark.md).

## Develop

`cargo test` needs no model. `tools/make_fixture.py`, `tools/make_golden.sh`,
`tools/make_chat_golden.py` and `tools/make_families.py` rebuild, from a colibri checkout, the test
models, the C engine's scores and the server's prompts and tool calls that the tests compare with;
`tests/families/gemma4.py`, from llama.cpp, a tiny Gemma 4 and what llama.cpp gives for it and for
gemma-4-E4B-it. `tools/linux.sh` runs the tests on Linux in Docker, for ARM or x86. `cargo bench --bench
kernels` and `cargo bench --bench disk -- <directory>` measure the parts.

Apache-2.0. See [NOTICE](NOTICE).

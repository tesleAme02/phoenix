"""A tiny Gemma 4 with random weights, and what llama.cpp gives for it.

    python3 -I tests/families/gemma4.py            writes tests/families/gemma4.gguf
    python3 -I tests/families/gemma4.py logits     writes tests/families/gemma4.logits
    python3 -I tests/families/gemma4.py tokens G   writes tests/families/gemma4-tokens.json
    python3 -I tests/families/gemma4.py template   writes tests/families/gemma4-template.json
    python3 -I tests/families/gemma4.py text       writes tests/families/gemma4-text.json
    python3 -I tests/families/gemma4.py gpu        writes tests/families/gemma4-gpu.json

The second asks a llama-server of llama.cpp b13660 (commit 4aec11771dacb1bb4cdd03a37cfc5021bef799da),
started on the CPU alone, without flash attention and with the cache of keys and values in f16:

    llama-server -m tests/families/gemma4.gguf --port 8019 -c 64 -dev none -ngl 0 -fa off -t 2

For each prefix of PROMPT, from 1 token to all 9, it asks /completion for one token at temperature 0
with the probabilities of the whole vocabulary before sampling, and keeps their logarithms: a row of
512 little-endian f32 a prefix. The token it samples may not be a special one or a byte: the server
says nothing of a token that leaves a character unfinished. That changes what it samples, not the
probabilities before sampling.

The third gives the tokens of TEXTS in gemma-4-E4B-it's GGUF, G, as llama-tokenize gives them (with
--no-bos), from the folder of llama.cpp b13660's programs in LLAMA_CPP.

The fourth asks /apply-template of a llama-server of b13660 that has gemma-4-E4B-it-Q4_K_M.gguf, on
port 8019, how its chat template writes CONVERSATIONS.

The fifth asks the same server, started on the CPU alone (-dev none -ngl 0 -fa off), to write 200 tokens
at temperature 0 after each of TEXTS_ASKED, and keeps the prompt's tokens, those written, and the 10
likeliest of each step with the logarithms of their probabilities before sampling.

The sixth asks the same server started on the M1's GPU (-ngl 99), which does not round the
activations to int8, for the 10 likeliest of each step of the fifth's tokens, with the logarithms
of their probabilities before sampling.

The model has the shape of gemma-4-E4B-it, small: 6 layers, of which the 4th and the 6th attend to
every position and the others to the last 4; the last 2 layers use the keys and values of the 3rd and
the 4th; heads of 16 in the local layers and of 32 in the others, whose rotation turns only 4 of
their 16 pairs; an embedding of 8 for every layer; the scores capped at 30.
"""
import json
import os
import random
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = [2, 3, 11, 29, 7, 41, 19, 23, 5]
LAYERS, D, HEADS, KV_HEADS, FFN, PER_LAYER, WINDOW = 6, 64, 2, 1, 128, 8, 4
LOCAL = [True, True, True, False, True, False]
HD_LOCAL, HD_GLOBAL, SHARED = 16, 32, 2

# The vocabulary: Gemma's special tokens, the 256 bytes, letters, a few of their unions, and tokens that
# fill it up to the 512 of the other families' tiny models.
SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|tool>", "<tool|>", "<|think|>", "<|turn>", "<turn|>"]
ADDED = ["<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", '<|"|>', "<|channel>", "<channel|>"]
LETTERS = ["\u2581", "\n", "\n\n", "a", "e", "h", "l", "o", "t"]
MERGES = [("\u2581", "t"), ("h", "e"), ("\u2581t", "he"), ("l", "l"), ("l", "o"), ("l", "lo"), ("\u2581", "a"), ("a", "t"),
          ("\u2581a", "t"), ("\u2581", "h"), ("\u2581h", "e"), ("\u2581he", "llo"), ("e", "a"), ("t", "e"), ("\u2581t", "e"),
          ("\u2581te", "a"), ("e", "l"), ("o", "o")]
TOKENS = SPECIAL + ADDED + [f"<0x{b:02X}>" for b in range(256)] + LETTERS + [a + b for a, b in MERGES]
TOKENS += [f"<unused{i}>" for i in range(512 - len(TOKENS))]
TYPES = [3] * len(SPECIAL) + [4] * len(ADDED) + [6] * 256 + [1] * (512 - len(SPECIAL) - len(ADDED) - 256)
VOCAB = len(TOKENS)
assert VOCAB == 512 and len(set(TOKENS)) == VOCAB


def gguf():
    rng = random.Random(20261223)

    def normal(n, std):
        return [rng.gauss(0.0, std) for _ in range(n)]

    def around(n, centre):
        return [centre + v for v in normal(n, 0.1)]

    tensors = []  # (name, dims, ggml type, bytes)

    def f32(name, dims, values):
        tensors.append((name, dims, 0, struct.pack(f"<{len(values)}f", *values)))

    def bf16(name, dims, values):
        # rounded to the nearest, ties to even, as llama.cpp's converter
        def half(v):
            b = struct.unpack("<I", struct.pack("<f", v))[0]
            return (b + 0x7FFF + ((b >> 16) & 1)) >> 16
        tensors.append((name, dims, 30, struct.pack(f"<{len(values)}H", *map(half, values))))

    def matrix(name, cols, rows, kind=f32):
        kind(name, [cols, rows], normal(cols * rows, cols ** -0.5))

    f32("token_embd.weight", [D, VOCAB], normal(D * VOCAB, 1 / 8))
    f32("per_layer_token_embd.weight", [PER_LAYER * LAYERS, VOCAB], normal(PER_LAYER * LAYERS * VOCAB, 1.0))
    matrix("per_layer_model_proj.weight", D, PER_LAYER * LAYERS, bf16)
    f32("per_layer_proj_norm.weight", [PER_LAYER], around(PER_LAYER, 1.0))
    f32("rope_freqs.weight", [HD_GLOBAL // 2], [1.0] * 4 + [1e30] * (HD_GLOBAL // 2 - 4))
    # large, for scores that the cap bends
    f32("output_norm.weight", [D], around(D, 8.0))
    for l in range(LAYERS):
        hd = HD_LOCAL if LOCAL[l] else HD_GLOBAL
        n = lambda s: f"blk.{l}.{s}.weight"
        f32(n("attn_norm"), [D], around(D, 1.0))
        matrix(n("attn_q"), D, HEADS * hd)
        matrix(n("attn_k"), D, KV_HEADS * hd)
        matrix(n("attn_v"), D, KV_HEADS * hd)
        matrix(n("attn_output"), HEADS * hd, D)
        f32(n("attn_q_norm"), [hd], around(hd, 1.0))
        f32(n("attn_k_norm"), [hd], around(hd, 1.0))
        f32(n("post_attention_norm"), [D], around(D, 1.0))
        f32(n("ffn_norm"), [D], around(D, 1.0))
        matrix(n("ffn_gate"), D, FFN)
        matrix(n("ffn_up"), D, FFN)
        matrix(n("ffn_down"), FFN, D)
        f32(n("post_ffw_norm"), [D], around(D, 1.0))
        matrix(n("inp_gate"), D, PER_LAYER)
        matrix(n("proj"), PER_LAYER, D)
        f32(n("post_norm"), [D], around(D, 1.0))
        f32(n("layer_output_scale"), [1], [rng.uniform(0.5, 1.0)])

    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    kv = []

    def put(key, ty, payload):
        kv.append(string(key) + struct.pack("<I", ty) + payload)

    def u32(key, v):
        put(key, 4, struct.pack("<I", v))

    def f(key, v):
        put(key, 6, struct.pack("<f", v))

    put("general.architecture", 8, string("gemma4"))
    put("general.name", 8, string("tiny gemma4"))
    for key, v in [("block_count", LAYERS), ("context_length", 2048), ("embedding_length", D), ("feed_forward_length", FFN),
                   ("attention.head_count", HEADS), ("attention.head_count_kv", KV_HEADS), ("attention.key_length", HD_GLOBAL),
                   ("attention.value_length", HD_GLOBAL), ("attention.sliding_window", WINDOW), ("attention.shared_kv_layers", SHARED),
                   ("embedding_length_per_layer_input", PER_LAYER), ("attention.key_length_swa", HD_LOCAL),
                   ("attention.value_length_swa", HD_LOCAL), ("rope.dimension_count", HD_GLOBAL), ("rope.dimension_count_swa", HD_LOCAL)]:
        u32("gemma4." + key, v)
    for key, v in [("rope.freq_base", 1e6), ("rope.freq_base_swa", 1e4), ("attention.layer_norm_rms_epsilon", 1e-6),
                   ("final_logit_softcapping", 30.0)]:
        f("gemma4." + key, v)
    put("gemma4.attention.sliding_window_pattern", 9, struct.pack("<IQ", 7, LAYERS) + bytes(LOCAL))
    put("tokenizer.ggml.model", 8, string("gemma4"))
    put("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(TOKENS)) + b"".join(map(string, TOKENS)))
    put("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(TYPES)) + struct.pack(f"<{len(TYPES)}i", *TYPES))
    put("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(MERGES)) + b"".join(string(f"{a} {b}") for a, b in MERGES))
    for key, v in [("bos", 2), ("eos", 9), ("unknown", 3), ("padding", 0), ("mask", 4)]:
        u32(f"tokenizer.ggml.{key}_token_id", v)
    put("tokenizer.ggml.add_bos_token", 7, b"\x01")
    put("tokenizer.ggml.add_space_prefix", 7, b"\x00")

    infos, data = b"", b""
    for name, dims, ty, raw in tensors:
        data += bytes(-len(data) % 32)
        infos += string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ty, len(data))
        data += raw
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + infos
    (HERE / "gemma4.gguf").write_bytes(head + bytes(-len(head) % 32) + data)


# What a tokenizer may get wrong: words, code, runs of newlines, bytes for what is not in the vocabulary,
# special tokens written in the text, spaces.
TEXTS = [
    "Hola, ¿cómo estás? Escribe una función en Python que invierta una lista.",
    "The quick brown fox jumps over the lazy dog.",
    "def f(x):\n    if x > 0:\n        return x * 2\n    return -x\n",
    'fn main() {\n\tprintln!("{}", 1 + 2);\n}\n',
    "\n",
    "\n\n",
    "a\n\n\nb",
    "\n" * 8,
    "\n" * 31,
    "\n" * 32,
    "\n" * 40 + "x",
    "Emoji: \U0001F600\U0001F389\U0001F469\u200d\U0001F4BB y banderas \U0001F1EA\U0001F1F8.",
    "中文测试：你好，世界。日本語のテキスト。한국어.",
    "rare CJK: \U0002070E\U00020731\U00020779 and controls: \x01\x07\x1b[0m",
    "<|turn>user\nHola<turn|>\n<|turn>model\n",
    "  leading and trailing spaces   ",
    "multiple     spaces\tand\ttabs",
    "Números: 3.14159, 1e-10, -42, 1,000,000 y https://example.com/a?b=c&d=e",
    'tokens <bos> and <eos> and <|"|>quoted<|"|> <|tool_call>call:f{}<tool_call|>',
    "Ünïcödé àccents, e\u0301 and é, ﬁ ligature",
]


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "El tiempo de una ciudad", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "La ciudad"}, "days": {"type": "integer"},
                                     "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "description": "Busca en la web", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object", "properties": {"lang": {"type": "string"}}}},
    "required": ["query"]}}}
CALL_1 = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lima", "days": 2}'}}
CALL_2 = {"id": "call_2", "type": "function", "function": {"name": "search", "arguments": '{"query": "lluvia en Lima", "filters": {"lang": "es"}}'}}
# Requests of OpenAI's API, as both servers take them.
CONVERSATIONS = {
    "system": {"messages": [{"role": "system", "content": "Eres un asistente breve."}, {"role": "user", "content": "¿Qué hora es en Madrid?"}]},
    "turns": {"messages": [{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "¡Hola! ¿En qué te ayudo?"},
                           {"role": "user", "content": "Cuéntame un chiste corto."}]},
    "tools": {"tools": [WEATHER, SEARCH], "messages": [{"role": "user", "content": "¿Qué tiempo hará en Lima?"}]},
    "call": {"tools": [WEATHER], "messages": [{"role": "user", "content": "¿Qué tiempo hace en Lima?"},
                                              {"role": "assistant", "content": "", "tool_calls": [CALL_1]},
                                              {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 21, "sky": "nublado"}'}]},
    "text_and_call": {"tools": [WEATHER], "messages": [{"role": "user", "content": "¿Qué tiempo hace en Lima?"},
                                                       {"role": "assistant", "content": "Lo miro.", "tool_calls": [CALL_1]},
                                                       {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 21}'}]},
    "thinking": {"chat_template_kwargs": {"enable_thinking": True},
                 "messages": [{"role": "system", "content": "Piensa antes de responder."}, {"role": "user", "content": "¿Cuánto es 17 por 23?"}]},
    "calls": {"tools": [WEATHER, SEARCH], "messages": [
        {"role": "user", "content": "¿Llueve en Lima?"}, {"role": "assistant", "content": "", "tool_calls": [CALL_1, CALL_2]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 21}'}, {"role": "tool", "tool_call_id": "call_2", "content": "Sin resultados"},
        {"role": "assistant", "content": "En Lima hacen 21 grados y no llueve."}, {"role": "user", "content": "Gracias"}]},
}


# An explanation, code and a problem.
TEXTS_ASKED = {
    "cielo": "Explícame con un ejemplo cotidiano por qué el cielo es azul al mediodía y rojizo al atardecer, y qué cambiaría en Marte.",
    "lru": "Write a Python class that implements an LRU cache with a maximum size in bytes, with get, put and delete methods. "
           "Explain the design briefly and include unit tests.",
    "tanque": "A tank is filled by two pipes in 6 and 9 hours and emptied by a drain in 12 hours. With everything open, how long does "
              "it take to fill? Show each step and verify the result.",
}


def post(server, path, body):
    req = urllib.request.Request(server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def text(server="http://127.0.0.1:8019"):
    out = {}
    for name, content in TEXTS_ASKED.items():
        ask = {"messages": [{"role": "user", "content": content}], "chat_template_kwargs": {"enable_thinking": False}}
        prompt = post(server, "/apply-template", ask)["prompt"]
        ids = post(server, "/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
        r = post(server, "/completion", {"prompt": ids, "n_predict": 200, "temperature": 0, "n_probs": 10, "post_sampling_probs": False,
                                         "cache_prompt": False, "return_tokens": True})
        steps = [{"id": p["id"], "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]]} for p in r["completion_probabilities"]]
        assert [s["id"] for s in steps] == r["tokens"], (len(steps), len(r["tokens"]))
        out[name] = {"prompt": ids, "text": r["content"], "steps": steps}
    (HERE / "gemma4-text.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")


def gpu(server="http://127.0.0.1:8019"):
    out = {}
    for name, case in json.loads((HERE / "gemma4-text.json").read_text()).items():
        ids, steps = list(case["prompt"]), []
        for step in case["steps"]:
            r = post(server, "/completion", {"prompt": ids, "n_predict": 1, "n_probs": 10, "post_sampling_probs": False,
                                             "temperature": 0, "cache_prompt": True})
            steps.append({"id": step["id"], "top": [[t["id"], t["logprob"]] for t in r["completion_probabilities"][0]["top_logprobs"]]})
            ids.append(step["id"])
        out[name] = {"prompt": case["prompt"], "steps": steps}
    (HERE / "gemma4-gpu.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")


def template(server="http://127.0.0.1:8019"):
    out = {}
    for name, body in CONVERSATIONS.items():
        # llama-server thinks unless told not to; phoenix only when asked
        body = {"chat_template_kwargs": {"enable_thinking": False}} | body
        req = urllib.request.Request(server + "/apply-template", json.dumps(body).encode(), {"Content-Type": "application/json"})
        out[name] = {"request": body, "prompt": json.load(urllib.request.urlopen(req))["prompt"]}
    (HERE / "gemma4-template.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


def tokens(gguf):
    out = []
    for text in TEXTS:
        tool = Path(os.environ["LLAMA_CPP"]) / "llama-tokenize"
        r = subprocess.run([tool, "-m", gguf, "--ids", "--log-disable", "--no-bos", "-p", text], capture_output=True, check=True)
        out.append({"text": text, "ids": json.loads(r.stdout.decode().strip().splitlines()[-1])})
    (HERE / "gemma4-tokens.json").write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n")


def logits(server="http://127.0.0.1:8019"):
    rows = []
    for n in range(1, len(PROMPT) + 1):
        body = {"prompt": PROMPT[:n], "n_predict": 1, "n_probs": VOCAB, "post_sampling_probs": False, "temperature": 0,
                "cache_prompt": False, "logit_bias": [[i, False] for i in range(TOKENS.index("\u2581"))]}
        req = urllib.request.Request(server + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        answer = json.load(urllib.request.urlopen(req))
        assert answer["tokens_evaluated"] == n, answer["tokens_evaluated"]
        top = answer["completion_probabilities"][0]["top_logprobs"]
        row = {t["id"]: t["logprob"] for t in top}
        assert sorted(row) == list(range(VOCAB)), len(row)
        rows.append(struct.pack(f"<{VOCAB}f", *(row[i] for i in range(VOCAB))))
    (HERE / "gemma4.logits").write_bytes(b"".join(rows))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["logits"]:
            logits()
        case ["tokens", g]:
            tokens(g)
        case ["template"]:
            template()
        case ["text"]:
            text()
        case ["gpu"]:
            gpu()
        case _:
            gguf()

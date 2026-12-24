"""A tiny Gemma 4 with random weights, and what llama.cpp gives for it.

    python3 -I tests/families/gemma4.py            writes tests/families/gemma4.gguf
    python3 -I tests/families/gemma4.py logits     writes tests/families/gemma4.logits

The second asks a llama-server of llama.cpp b13660 (commit 4aec11771dacb1bb4cdd03a37cfc5021bef799da),
started on the CPU alone, without flash attention and with the cache of keys and values in f16:

    llama-server -m tests/families/gemma4.gguf --port 8019 -c 64 -dev none -ngl 0 -fa off -t 2

For each prefix of PROMPT, from 1 token to all 9, it asks /completion for one token at temperature 0
with the probabilities of the whole vocabulary before sampling, and keeps their logarithms: a row of
300 little-endian f32 a prefix. The token it samples may not be a special one or a byte: the server
says nothing of a token that leaves a character unfinished. That changes what it samples, not the
probabilities before sampling.

The model has the shape of gemma-4-E4B-it, small: 6 layers, of which the 4th and the 6th attend to
every position and the others to the last 4; the last 2 layers use the keys and values of the 3rd and
the 4th; heads of 16 in the local layers and of 32 in the others, whose rotation turns only 4 of
their 16 pairs; an embedding of 8 for every layer; the scores capped at 30.
"""
import json
import random
import struct
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = [2, 3, 11, 29, 7, 41, 19, 23, 5]
LAYERS, D, HEADS, KV_HEADS, FFN, PER_LAYER, WINDOW = 6, 64, 2, 1, 128, 8, 4
LOCAL = [True, True, True, False, True, False]
HD_LOCAL, HD_GLOBAL, SHARED = 16, 32, 2

# The vocabulary: Gemma's special tokens, the 256 bytes, letters and a few of their unions.
SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|tool>", "<tool|>", "<|think|>", "<|turn>", "<turn|>"]
ADDED = ["<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", '<|"|>', "<|channel>", "<channel|>"]
LETTERS = ["\u2581", "\n", "\n\n", "a", "e", "h", "l", "o", "t"]
MERGES = [("\u2581", "t"), ("h", "e"), ("\u2581t", "he"), ("l", "l"), ("l", "o"), ("l", "lo"), ("\u2581", "a"), ("a", "t"),
          ("\u2581a", "t"), ("\u2581", "h"), ("\u2581h", "e"), ("\u2581he", "llo"), ("e", "a"), ("t", "e"), ("\u2581t", "e"),
          ("\u2581te", "a"), ("e", "l"), ("o", "o")]
TOKENS = SPECIAL + ADDED + [f"<0x{b:02X}>" for b in range(256)] + LETTERS + [a + b for a, b in MERGES]
TYPES = [3] * len(SPECIAL) + [4] * len(ADDED) + [6] * 256 + [1] * (len(LETTERS) + len(MERGES))
assert len(TOKENS) == 300 and len(set(TOKENS)) == 300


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

    f32("token_embd.weight", [D, 300], normal(D * 300, 1 / 8))
    f32("per_layer_token_embd.weight", [PER_LAYER * LAYERS, 300], normal(PER_LAYER * LAYERS * 300, 1.0))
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


def logits(server="http://127.0.0.1:8019"):
    rows = []
    for n in range(1, len(PROMPT) + 1):
        body = {"prompt": PROMPT[:n], "n_predict": 1, "n_probs": 300, "post_sampling_probs": False, "temperature": 0,
                "cache_prompt": False, "logit_bias": [[i, False] for i in range(TOKENS.index("\u2581"))]}
        req = urllib.request.Request(server + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        answer = json.load(urllib.request.urlopen(req))
        assert answer["tokens_evaluated"] == n, answer["tokens_evaluated"]
        top = answer["completion_probabilities"][0]["top_logprobs"]
        row = {t["id"]: t["logprob"] for t in top}
        assert sorted(row) == list(range(300)), len(row)
        rows.append(struct.pack("<300f", *(row[i] for i in range(300))))
    (HERE / "gemma4.logits").write_bytes(b"".join(rows))


if __name__ == "__main__":
    logits() if sys.argv[1:] == ["logits"] else gguf()

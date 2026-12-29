"""A tiny Gemma 4 as Google's mobile checkpoints have it, and the scores that their formulas give for it.

    python3 -I tests/families/gemma4-mobile.py [folder]

writes tests/families/gemma4-mobile.logits: after each token of PROMPT, a row of 512 little-endian f32.
tests/common/mobile.rs makes the same model, number by number and in the same order, so the repository
keeps its scores only. With a folder, it writes the model's model.safetensors there too.

The products are those of transformers' integrations/gemma_quant.py: the input rounded to 8 bits with a
fixed scale, whole weights with a scale for each row, and the output rounded to 8 bits with another fixed
scale. The layers are those of its modeling_gemma4.py. Two things are phoenix's own, as with every other
model: attention goes over whole numbers, and the last state is rounded to 8 bits, each 32 values with
their own scale, before it multiplies the vocabulary; Google's formulas leave both as they are. Queries, keys
and values are rounded to 8 bits, each head's with its own scale, and the weights of a query, by the scales of
the values, so that the largest is 16383 or they add up to 132,000.

The model has 4 layers, of which the 2nd and the 4th attend to every position and the others to the last
4; the last 2 use the keys and values of the first 2; heads of 16 in the local layers and of 32 in the
others, whose rotation turns 4 of their 16 pairs.
"""
import json
import math
import struct
import sys
from pathlib import Path

PROMPT = [2, 3, 11, 29, 7, 41, 19, 23, 5]
LAYERS, D, HEADS, FFN, P, WINDOW, VOCAB, OWN = 4, 256, 2, 320, 256, 4, 512, 2
HD = [16, 32, 16, 32]
state = 20261227


def number():
    global state
    state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
    return state >> 32


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


tensors = {}  # name: (dtype, shape, bytes)


def raw(name, dtype, shape):
    tensors[name] = (dtype, shape, bytes(number() >> 24 for _ in range(shape[0] * shape[1])))


def floats(name, shape, lo, hi):
    n = math.prod(shape)
    tensors[name] = ("F32", shape, b"".join(struct.pack("<f", lo + (hi - lo) * number() / 2**32) for _ in range(n)))


def bf16(name, shape, lo, hi):
    n = math.prod(shape)
    tensors[name] = ("BF16", shape, b"".join(struct.pack("<f", lo + (hi - lo) * number() / 2**32)[2:] for _ in range(n)))


def scalar(name, v):
    tensors[name] = ("F32", [], struct.pack("<f", v))


def linear(name, rows, cols, bits, scale):
    """Weights whose products are about as large as what they multiply."""
    raw(f"{name}.weight", "I8" if bits == 8 else "U8", [rows, cols * bits // 8])
    size = (74.0 if bits == 8 else 4.6) * math.sqrt(cols)
    floats(f"{name}.weight_scale", [rows, 1], 0.7 / size, 1.3 / size)
    scalar(f"{name}.input_activation_scale", scale)
    floats(f"{name}.output_activation_scale", [], 0.02, 0.03)


def make():
    top = "model.language_model."
    raw(top + "embed_tokens.embedding_quantized", "U8", [VOCAB, D // 4])
    floats(top + "embed_tokens.embedding_scale", [VOCAB, 1], 0.04, 0.08)
    tensors["lm_head.weight"] = tensors[top + "embed_tokens.embedding_quantized"]
    tensors["lm_head.weight_scale"] = tensors[top + "embed_tokens.embedding_scale"]
    scalar("lm_head.input_activation_scale", 0.0)
    scalar("lm_head.output_activation_scale", 0.0)
    raw(top + "embed_tokens_per_layer.embedding_quantized", "U8", [VOCAB, LAYERS * P // 4])
    floats(top + "embed_tokens_per_layer.embedding_scale", [VOCAB, LAYERS], 0.03, 0.1)
    bf16(top + "per_layer_model_projection.weight", [LAYERS * P, D], -0.1, 0.1)
    bf16(top + "per_layer_projection_norm.weight", [P], 0.9, 1.1)
    # of both signs, or every score would be near the cap: the mean of whole numbers of 2 bits is not 0
    bf16(top + "norm.weight", [D], -9.0, 9.0)
    # what sees pictures: left out
    bf16("model.vision_tower.std_scale", [3], 0.0, 1.0)
    for l in range(LAYERS):
        n, hd = f"{top}layers.{l}.", HD[l]
        for norm in ["input", "post_attention", "pre_feedforward", "post_feedforward"]:
            bf16(f"{n}{norm}_layernorm.weight", [D], 0.8, 1.2)
        bf16(n + "post_per_layer_input_norm.weight", [D], 0.8, 1.2)
        bf16(n + "layer_scalar", [1], 0.5, 1.0)
        bf16(n + "self_attn.q_norm.weight", [hd], 0.8, 1.2)
        if l < OWN:
            bf16(n + "self_attn.k_norm.weight", [hd], 0.8, 1.2)
        linear(n + "self_attn.q_proj", HEADS * hd, D, 4, 0.022)
        linear(n + "self_attn.k_proj", hd, D, 4, 0.022)
        linear(n + "self_attn.v_proj", hd, D, 4, 0.022)
        linear(n + "self_attn.o_proj", D, HEADS * hd, 4, 0.017)
        linear(n + "mlp.gate_proj", FFN, D, 4, 0.023)
        linear(n + "mlp.up_proj", FFN, D, 4, 0.023)
        linear(n + "mlp.down_proj", D, FFN, 4, 0.021)
        linear(n + "per_layer_input_gate", P, D, 8, 0.031)
        linear(n + "per_layer_projection", D, P, 8, 0.019)


def values(name):
    dtype, _, b = tensors[name]
    if dtype == "BF16":
        return [struct.unpack("<f", b"\0\0" + b[i:i + 2])[0] for i in range(0, len(b), 2)]
    return list(struct.unpack(f"<{len(b) // 4}f", b))


def row(b, bits):
    if bits == 8:
        return [v - 256 if v > 127 else v for v in b]
    each = 8 // bits
    return [(v >> (bits * k) & (1 << bits) - 1) - (1 << bits - 1) for v in b for k in range(each)]


def clip(v):
    return max(-128, min(127, round(v)))


class Linear:
    def __init__(self, name):
        dtype, (rows, width), b = tensors[f"{name}.weight"]
        self.rows = [row(b[r * width:][:width], 8 if dtype == "I8" else 4) for r in range(rows)]
        self.scales = values(f"{name}.weight_scale")
        self.input, self.output = (values(f"{name}.{s}_activation_scale")[0] for s in ["input", "output"])

    def __call__(self, x):
        codes = [clip(v / self.input) for v in x]
        sums = (sum(map(int.__mul__, w, codes)) for w in self.rows)
        return [clip(s * self.input * scale / self.output) * self.output for s, scale in zip(sums, self.scales)]


def rms_norm(x, w, eps=1e-6):
    s = 1 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * s * w for v, w in zip(x, w)]


def gelu(v):
    return 0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v**3)))


def rope(x, pos, theta, pairs):
    half, y = len(x) // 2, list(x)
    for j in range(pairs):
        a = pos / theta ** (2 * j / len(x))
        y[j], y[half + j] = x[j] * math.cos(a) - x[half + j] * math.sin(a), x[half + j] * math.cos(a) + x[j] * math.sin(a)
    return y


def whole(x):
    scale = max(map(abs, x)) / 127
    # a float: what is halfway between two whole numbers is often so exactly, as the values come from few of them
    return [round(f32(v / scale)) for v in x], scale


def logits():
    top = "model.language_model."
    embed, scale = tensors[top + "embed_tokens.embedding_quantized"][2], values(top + "embed_tokens.embedding_scale")
    embed = [[v * scale[r] for v in row(embed[r * D // 4:][:D // 4], 2)] for r in range(VOCAB)]
    table, table_scale = tensors[top + "embed_tokens_per_layer.embedding_quantized"][2], values(top + "embed_tokens_per_layer.embedding_scale")
    project, project_norm = values(top + "per_layer_model_projection.weight"), values(top + "per_layer_projection_norm.weight")
    names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
             "mlp.down_proj", "per_layer_input_gate", "per_layer_projection"]
    weights = [{s: Linear(f"{top}layers.{l}.{s}") for s in names} for l in range(LAYERS)]
    kept = [([], []) for _ in range(OWN)]
    out = []
    for pos, token in enumerate(PROMPT):
        x = [v * math.sqrt(D) for v in embed[token]]
        own = row(table[token * LAYERS * P // 4:][:LAYERS * P // 4], 2)
        layer_inputs = []
        for l in range(LAYERS):
            projected = [sum(map(float.__mul__, project[r * D:][:D], x)) / math.sqrt(D) for r in range(l * P, l * P + P)]
            mine = [v * table_scale[token * LAYERS + l] * math.sqrt(P) for v in own[l * P:][:P]]
            layer_inputs.append([(a + b) / math.sqrt(2) for a, b in zip(rms_norm(projected, project_norm), mine)])
        for l in range(LAYERS):
            n, w, hd, local = f"{top}layers.{l}.", weights[l], HD[l], l % 2 == 0
            norm = lambda s: values(f"{n}{s}.weight")
            turn = lambda h: rope(h, pos, 1e4, hd // 2) if local else rope(h, pos, 1e6, hd // 8)
            h = rms_norm(x, norm("input_layernorm"))
            q = w["self_attn.q_proj"](h)
            q = [turn(rms_norm(q[i * hd:][:hd], norm("self_attn.q_norm"))) for i in range(HEADS)]
            if l < OWN:
                kept[l][0].append(whole(turn(rms_norm(w["self_attn.k_proj"](h), norm("self_attn.k_norm")))))
                kept[l][1].append(whole(rms_norm(w["self_attn.v_proj"](h), [1.0] * hd)))
            keys, vals = kept[l if l < OWN else l - OWN]
            first, o = max(0, pos + 1 - WINDOW) if local else 0, []
            for q, scale in map(whole, q):
                s = [sum(map(int.__mul__, q, k)) * scale * key_scale for k, key_scale in keys[first:]]
                e = [math.exp(v - max(s)) for v in s]
                e = [e_ / sum(e) * value_scale for e_, (_, value_scale) in zip(e, vals[first:])]
                by = min(16383 / max(e), (132000 - len(e) / 2) / sum(e))
                o += [sum(round(e * by) * v[j] for e, (v, _) in zip(e, vals[first:])) / by for j in range(hd)]
            add = lambda x, y, name: [a + b for a, b in zip(x, rms_norm(y, norm(name)))]
            x = add(x, w["self_attn.o_proj"](o), "post_attention_layernorm")
            h = rms_norm(x, norm("pre_feedforward_layernorm"))
            inner = [gelu(g) * u for g, u in zip(w["mlp.gate_proj"](h), w["mlp.up_proj"](h))]
            x = add(x, w["mlp.down_proj"](inner), "post_feedforward_layernorm")
            e = [gelu(g) * t for g, t in zip(w["per_layer_input_gate"](x), layer_inputs[l])]
            x = add(x, w["per_layer_projection"](e), "post_per_layer_input_norm")
            x = [v * values(n + "layer_scalar")[0] for v in x]
        x = rms_norm(x, values(top + "norm.weight"))
        for i in range(0, D, 32):
            most = max(map(abs, x[i:i + 32]))
            x[i:i + 32] = [round(v * 127 / most) * most / 127 for v in x[i:i + 32]]
        out += [30 * math.tanh(sum(map(float.__mul__, w, x)) / 30) for w in embed]
    return out


make()
if len(sys.argv) > 1:
    header, data = {}, b""
    for name, (dtype, shape, b) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(b)]}
        data += b
    header = json.dumps(header).encode()
    (Path(sys.argv[1]) / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
scores = logits()
Path(__file__).with_suffix(".logits").write_bytes(struct.pack(f"<{len(scores)}f", *scores))

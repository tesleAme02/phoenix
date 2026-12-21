#!/usr/bin/env python3
"""Writes tests/families: a tiny random GGUF of each family, and the C engine's scores for it.

    python3 tools/make_families.py <colibri checkout>
"""
import json, math, os, random, shutil, struct, subprocess, sys, tempfile
colibri = os.path.abspath(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(here, '..', 'tests', 'families')
tk = json.load(open(colibri + '/c/tests/tok_gpt2_tiny.json'))
H, HD, A, KV, V, E, K, I, SH, LAYERS = 64, 32, 4, 2, 512, 8, 2, 64, 96, 8
KD, KH, VH, CONV = 16, 2, 4, 4
st = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
u = lambda v: struct.pack('<II', 4, v)
fl = lambda v: struct.pack('<If', 6, v)
s8 = lambda v: struct.pack('<I', 8) + st(v)
sa = lambda x: struct.pack('<IIQ', 9, 8, len(x)) + b''.join(st(s) for s in x)

def model(arch):
    r = random.Random(arch); delta = arch.startswith('qwen35'); moe = arch.endswith('moe'); ts = []
    f16 = lambda v: struct.pack('<e', v)
    rb = lambda n: bytes(r.getrandbits(8) for _ in range(n))
    def add(name, dims, kind, mean=0, sd=.1):
        n = math.prod(dims)
        if kind == 0: data = b''.join(struct.pack('<f', mean + r.gauss(0, sd)) for _ in range(n))
        elif kind == 1: data = b''.join(f16(mean + r.gauss(0, sd)) for _ in range(n))
        elif kind == 8: data = b''.join(f16(.0017) + bytes((r.randrange(-127, 128)) & 255 for _ in range(32)) for _ in range(n // 32))
        elif kind == 2: data = b''.join(f16(.027) + rb(16) for _ in range(n // 32))        # Q4_0
        elif kind == 20: data = b''.join(f16(.0018) + rb(16) for _ in range(n // 32))      # IQ4_NL
        ts.append((name, dims, kind, data))
    add('token_embd.weight', [H, V], 8); add('output_norm.weight', [H], 0, 1)
    if arch != 'qwen35': add('output.weight', [H, V], 2)   # that one takes the embedding's
    for l in range(LAYERS):
        p = 'blk.%d.' % l
        add(p + 'attn_norm.weight', [H], 0, 1); add(p + ('post_attention_norm' if delta else 'ffn_norm') + '.weight', [H], 0, 1)
        if delta and (l + 1) % 4:
            ch = 2 * KH * KD + VH * KD
            add(p + 'attn_qkv.weight', [H, ch], 8); add(p + 'attn_gate.weight', [H, VH * KD], 20); add(p + 'ssm_out.weight', [VH * KD, H], 8)
            add(p + 'ssm_a', [VH], 0, -1); add(p + 'ssm_dt.bias', [VH], 0, 0, .5); add(p + 'ssm_norm.weight', [KD], 0, 1)
            add(p + 'ssm_alpha.weight', [H, VH], 0); add(p + 'ssm_beta.weight', [H, VH], 0); add(p + 'ssm_conv1d.weight', [CONV, ch], 0, 0, .5)
        else:
            add(p + 'attn_q.weight', [H, A * HD * (2 if delta else 1)], 8); add(p + 'attn_k.weight', [H, KV * HD], 2)
            add(p + 'attn_v.weight', [H, KV * HD], 8); add(p + 'attn_output.weight', [A * HD, H], 8)
            add(p + 'attn_q_norm.weight', [HD], 0, 1); add(p + 'attn_k_norm.weight', [HD], 0, 1)
        if moe:
            add(p + 'ffn_gate_inp.weight', [H, E], 0)
            for n, d in (('gate', [H, I, E]), ('up', [H, I, E]), ('down', [I, H, E])): add(p + 'ffn_%s_exps.weight' % n, d, 20 if l % 2 else 2)
            if delta:
                add(p + 'ffn_gate_inp_shexp.weight', [H], 0)
                for n, d in (('gate', [H, SH]), ('up', [H, SH]), ('down', [SH, H])): add(p + 'ffn_%s_shexp.weight' % n, d, 8)
        else:
            for n, d in (('gate', [H, SH]), ('up', [H, SH]), ('down', [SH, H])): add(p + 'ffn_%s.weight' % n, d, 8)
    toks = ['<unused%d>' % i for i in range(V)]
    for k, i in tk['model']['vocab'].items(): toks[i] = k
    ty = [1] * 405 + [5] * (V - 405)
    for a in tk['added_tokens']: toks[a['id']] = a['content']; ty[a['id']] = 3
    q = arch + '.'
    kv = {'general.architecture': s8(arch), 'general.name': s8('tiny ' + arch), 'general.alignment': u(32),
          q + 'block_count': u(LAYERS), q + 'context_length': u(4096), q + 'embedding_length': u(H), q + 'attention.head_count': u(A), q + 'attention.head_count_kv': u(KV),
          q + 'attention.key_length': u(HD), q + 'attention.value_length': u(HD), q + 'rope.freq_base': fl(1e7), q + 'attention.layer_norm_rms_epsilon': fl(1e-6),
          'tokenizer.ggml.model': s8('gpt2'), 'tokenizer.ggml.pre': s8('qwen35' if delta else 'qwen2'), 'tokenizer.ggml.tokens': sa(toks),
          'tokenizer.ggml.merges': sa([m if isinstance(m, str) else ' '.join(m) for m in tk['model']['merges']]),
          'tokenizer.ggml.token_type': struct.pack('<IIQ', 9, 5, V) + struct.pack('<%di' % V, *ty), 'tokenizer.ggml.eos_token_id': u(405)}
    if moe: kv.update({q + 'expert_count': u(E), q + 'expert_used_count': u(K), q + 'expert_feed_forward_length': u(I)})
    if moe and delta: kv[q + 'expert_shared_feed_forward_length'] = u(SH)
    if not moe: kv[q + 'feed_forward_length'] = u(SH)
    if delta: kv.update({q + 'full_attention_interval': u(4), q + 'rope.dimension_count': u(HD // 4), q + 'ssm.conv_kernel': u(CONV), q + 'ssm.state_size': u(KD),
                         q + 'ssm.group_count': u(KH), q + 'ssm.time_step_rank': u(VH), q + 'ssm.inner_size': u(VH * KD)})
    b = b'GGUF' + struct.pack('<IQQ', 3, len(ts), len(kv)) + b''.join(st(k) + v for k, v in kv.items()); data = b''
    for n, d, t, p in ts:
        b += st(n) + struct.pack('<I', len(d)) + b''.join(struct.pack('<Q', x) for x in d) + struct.pack('<IQ', t, len(data)); data += p; data += b'\0' * (-len(data) % 32)
    return b + b'\0' * (-len(b) % 32) + data

tmp = tempfile.mkdtemp(); os.makedirs(out, exist_ok=True)
subprocess.run(['cc', '-O3', '-w', colibri + '/c/qwen36.c', '-I' + colibri + '/c', '-lm', '-o', tmp + '/qwen36'], check=True)
ids = [3, 11, 29, 7, 41, 19]
json.dump({'prompt_ids': ids, 'full_ids': ids + [0] * 40}, open(tmp + '/ref.json', 'w'))
for arch in ('qwen3', 'qwen35moe', 'qwen35'):
    path = os.path.join(out, arch + '.gguf'); open(path, 'wb').write(model(arch))
    subprocess.run([sys.executable, colibri + '/c/tools/gguf_import.py', path, tmp + '/' + arch], check=True, stdout=subprocess.DEVNULL)
    env = dict(os.environ, SNAP=tmp + '/' + arch, DUMP=tmp + '/out', COLI_TEMP='0', COLI_LOOKUP='0')
    log = subprocess.run([tmp + '/qwen36', '8', '8'], cwd=tmp, env=env, capture_output=True, text=True, errors='replace')
    size = os.path.getsize(tmp + '/out') if os.path.exists(tmp + '/out') else 0
    print(arch, os.path.getsize(path), 'bytes; scores of', size / 4 / V, 'tokens')
    if size != 40 * 4 * V: print(log.stdout[-1500:], log.stderr[-1500:]); sys.exit(1)
    shutil.move(tmp + '/out', os.path.join(out, arch + '.logits'))
shutil.rmtree(tmp)

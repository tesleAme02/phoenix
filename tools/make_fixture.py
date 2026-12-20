#!/usr/bin/env python3
"""Writes tests/fixture: a tiny random qwen3moe model in colibri's packed container.

    python3 tools/make_fixture.py <colibri checkout>
"""
import json, os, random, shutil, struct, subprocess, sys, tempfile
r=random.Random(7); colibri=sys.argv[1]; out=tempfile.mkdtemp()
tk=json.load(open(colibri+'/c/tests/tok_gpt2_tiny.json'))
H,I,L,A,KV,HD,E,K,V=256,256,2,4,2,64,8,2,512
f16=lambda v:struct.pack('<e',v)
rb=lambda n:bytes(r.getrandbits(8) for _ in range(n))
def blk(t):
    if t==10:return rb(16)+rb(64)+f16(.004)+f16(.004)
    if t==11:return rb(32)+rb(64)+rb(12)+f16(.0015)
    if t==12:return f16(.0006)+f16(.0045)+rb(12)+rb(128)
    if t==14:return rb(128)+rb(64)+bytes(r.randrange(20,60) for _ in range(16))+f16(.0002)
ts=[]
def add(n,d,t):
    e=1
    for x in d:e*=x
    ts.append((n,d,t,b''.join(struct.pack('<f',1+r.gauss(0,.1)) for _ in range(e)) if t==0 else b''.join(blk(t) for _ in range(e//256))))
add('token_embd.weight',[H,V],10);add('output.weight',[H,V],14);add('output_norm.weight',[H],0)
for l in range(L):
    p='blk.%d.'%l
    add(p+'attn_norm.weight',[H],0);add(p+'ffn_norm.weight',[H],0)
    add(p+'attn_q.weight',[H,A*HD],10);add(p+'attn_k.weight',[H,KV*HD],10);add(p+'attn_v.weight',[H,KV*HD],12);add(p+'attn_output.weight',[A*HD,H],11)
    add(p+'attn_q_norm.weight',[HD],0);add(p+'attn_k_norm.weight',[HD],0)
    add(p+'ffn_gate_inp.weight',[H,E],0)
    for n,t in(('gate',10),('up',10),('down',11 if l==0 else 10)):add(p+'ffn_%s_exps.weight'%n,[H,I,E],t)
st=lambda s:struct.pack('<Q',len(s.encode()))+s.encode()
toks=['<unused%d>'%i for i in range(V)]
for k,i in tk['model']['vocab'].items():toks[i]=k
ty=[5]*V
for i in range(405):ty[i]=1
for a in tk['added_tokens']:toks[a['id']]=a['content'];ty[a['id']]=3
mg=[m if isinstance(m,str) else ' '.join(m) for m in tk['model']['merges']]
u=lambda v:struct.pack('<II',4,v)
fl=lambda v:struct.pack('<If',6,v)
sa=lambda x:struct.pack('<IIQ',9,8,len(x))+b''.join(st(s) for s in x)
q='qwen3moe.'
kv={'general.architecture':struct.pack('<I',8)+st('qwen3moe'),'general.name':struct.pack('<I',8)+st('tiny'),'general.alignment':u(32),
q+'block_count':u(L),q+'context_length':u(4096),q+'embedding_length':u(H),q+'feed_forward_length':u(I),q+'attention.head_count':u(A),q+'attention.head_count_kv':u(KV),
q+'rope.freq_base':fl(1e7),q+'attention.layer_norm_rms_epsilon':fl(1e-6),q+'expert_used_count':u(K),q+'attention.key_length':u(HD),q+'attention.value_length':u(HD),q+'expert_count':u(E),q+'expert_feed_forward_length':u(I),q+'expert_shared_feed_forward_length':u(0),
'tokenizer.ggml.model':struct.pack('<I',8)+st('gpt2'),'tokenizer.ggml.pre':struct.pack('<I',8)+st('qwen2'),'tokenizer.ggml.tokens':sa(toks),'tokenizer.ggml.merges':sa(mg),'tokenizer.ggml.token_type':struct.pack('<IIQ',9,5,V)+struct.pack('<%di'%V,*ty),'tokenizer.ggml.eos_token_id':u(405)}
b=b'GGUF'+struct.pack('<IQQ',3,len(ts),len(kv))
for k,v in kv.items():b+=st(k)+v
off=0;data=b''
for n,d,t,p in ts:
    b+=st(n)+struct.pack('<I',len(d))+b''.join(struct.pack('<Q',x) for x in d)+struct.pack('<IQ',t,len(data)); data+=p; data+=b'\0'*(-len(data)%32)
b+=b'\0'*(-len(b)%32)
open(out+'/tiny.gguf','wb').write(b+data)
dst=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','tests','fixture')
shutil.rmtree(dst,ignore_errors=True)
subprocess.run([sys.executable,colibri+'/c/tools/gguf_import.py',out+'/tiny.gguf',dst,'--mode','copy'],check=True)
shutil.rmtree(out)

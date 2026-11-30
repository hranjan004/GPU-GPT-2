#!/usr/bin/env python3
"""INT8 quantization, bit-exact integer reference, and export for the RV32I firmware.

Integer inference specification (implemented identically in firmware/gpt_infer.c):
  activations h: int32 fixed point Q.8 (real = h/256)
  LayerNorm   : gamma/beta folded into the following linear layer; normalized values are
                quantized with a fixed scale 1/32:  mean=(sum+32)>>6, var=(sum dl^2)>>6 + 1,
                std=isqrt(var), R=(2^21+std/2)//std, n=clamp((dl*R+2^15)>>16, +-127)
  linear      : acc = sum int8*int8 (accelerator); y = ((acc*M[n] + 2^23) >> 24) + b[n]
  requantize  : x_q = clamp((x + 2^(s-1)) >> s, +-127) with a per-tensor shift s (calibrated)
  attention   : qs=q>>3, ks=k>>3 (cached int16), raw=sum qs*ks, s8=raw>>4 (= q.k/sqrt(16), Q.8)
                e=EXP[min((max-s8)>>4,255)] (Q.12), p=(e*4096+sum/2)//sum, o=(sum p*v + 2048)>>12
  GELU        : 257-entry table on [-8,8] step 1/16 with linear interpolation; x<-8 -> 0, x>=8 -> x
  output      : head = token embedding * final-LN gamma (stored separately as int8), argmax (first max)
All shifts are arithmetic (floor), all divisions are on non-negative values.
"""
import argparse,json,math,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tasks as T

SH=24; LN_SCALE_SHIFT=5   # LN output LSB = 1/32
I32=2**31

def rnd(x): return (np.sign(x)*np.floor(np.abs(x)+0.5)).astype(np.int64)

def chk(x,bits,what):
    m=int(np.abs(np.asarray(x)).max()) if np.size(x) else 0
    if m>=2**(bits-1): raise OverflowError(f'{what}: |{m}| exceeds int{bits}')
    return x

def gelu(x): return 0.5*x*(1+np.tanh(math.sqrt(2/math.pi)*(x+0.044715*x**3)))
EXP=[int(math.floor(4096*math.exp(-k/16)+0.5)) for k in range(256)]
GELU=[int(rnd(np.array(256*gelu((i-128)/16)))) for i in range(257)]

# ---------------- float reference (numpy) ----------------
def float_forward(P,cfg,idx):
    d,h,L=cfg['d'],cfg['heads'],cfg['layers'];B,S=idx.shape;hd=d//h
    def ln(x,g,b): m=x.mean(-1,keepdims=True);v=((x-m)**2).mean(-1,keepdims=True);return (x-m)/np.sqrt(v+1e-5)*g+b
    x=P['wte.weight'][idx]+P['wpe.weight'][:S];stats=[]
    mask=np.triu(np.full((S,S),-np.inf),1)
    for l in range(L):
        p=lambda n:P[f'blocks.{l}.{n}']
        qkv=ln(x,p('ln1.weight'),p('ln1.bias'))@p('qkv.weight').T+p('qkv.bias')
        q,k,v=np.split(qkv,3,-1)
        q=q.reshape(B,S,h,hd).transpose(0,2,1,3);k=k.reshape(B,S,h,hd).transpose(0,2,1,3);v=v.reshape(B,S,h,hd).transpose(0,2,1,3)
        a=q@k.transpose(0,1,3,2)/math.sqrt(hd)+mask;a=np.exp(a-a.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
        o=(a@v).transpose(0,2,1,3).reshape(B,S,d)
        x=x+o@p('proj.weight').T+p('proj.bias')
        f=ln(x,p('ln2.weight'),p('ln2.bias'))@p('fc.weight').T+p('fc.bias');g=gelu(f)
        x=x+g@p('fc2.weight').T+p('fc2.bias')
        stats.append((np.abs(o).max(),np.abs(g).max(),np.abs(x).max()))
    y=ln(x,P['lnf.weight'],P['lnf.bias'])@P['wte.weight'].T
    return y,stats

# ---------------- quantization ----------------
def quant_linear(W,b,s_in):
    s=np.abs(W).max(1)/127.0;s[s==0]=1.0
    Wq=np.clip(rnd(W/s[:,None]),-127,127)
    M=rnd(s*s_in*256*2**SH);bq=rnd(b*256)
    chk(M,32,'M');chk(bq,32,'bias')
    return {'W':Wq.astype(np.int8),'M':M.astype(np.int64),'b':bq.astype(np.int64)}

def shift_for(maxabs):
    s=0
    while maxabs*256/2**s>127: s+=1
    return s

def quantize(P,cfg,calib):
    L=cfg['layers'];Q={'cfg':cfg,'layers':[]}
    ln_in=1/2**LN_SCALE_SHIFT
    for l in range(L):
        p=lambda n:P[f'blocks.{l}.{n}']
        g1,b1,g2,b2=p('ln1.weight'),p('ln1.bias'),p('ln2.weight'),p('ln2.bias')
        s_attn=shift_for(calib[l][0]);s_gelu=shift_for(calib[l][1])
        lay={'qkv':quant_linear(p('qkv.weight')*g1[None],p('qkv.bias')+p('qkv.weight')@b1,ln_in),
             'proj':quant_linear(p('proj.weight'),p('proj.bias'),2**s_attn/256),
             'fc':quant_linear(p('fc.weight')*g2[None],p('fc.bias')+p('fc.weight')@b2,ln_in),
             'fc2':quant_linear(p('fc2.weight'),p('fc2.bias'),2**s_gelu/256),
             's_attn':s_attn,'s_gelu':s_gelu}
        Q['layers'].append(lay)
    E=P['wte.weight']
    Q['head']=quant_linear(E*P['lnf.weight'][None],E@P['lnf.bias'],ln_in)
    Q['wte']=chk(rnd(E*256),16,'wte');Q['wpe']=chk(rnd(P['wpe.weight']*256),16,'wpe')
    return Q

# ---------------- bit-exact integer reference (batched) ----------------
def isqrt(v):
    r=np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    for _ in range(3):
        r=np.where(r*r>v,r-1,r);r=np.where((r+1)*(r+1)<=v,r+1,r)
    return r

def ln_q(h):
    chk(h,32,'h');s=h.sum(-1,keepdims=True);chk(s,32,'ln sum')
    mean=(s+32)>>6;dl=h-mean;chk(dl,16,'ln deviation')
    var=((dl*dl).sum(-1,keepdims=True)>>6)+1;chk(var,33,'var')
    std=isqrt(var);R=(2**21+(std>>1))//std
    t=dl*R;chk(t,32,'dl*R')
    return np.clip((t+2**15)>>16,-127,127)

def linear(xq,q):
    acc=xq@q['W'].astype(np.int64).T;chk(acc,32,'acc')
    y=((acc*q['M']+2**(SH-1))>>SH)+q['b'];chk(y,32,'linear out')
    return y

def requant(x,s): return np.clip(x if s==0 else (x+(1<<(s-1)))>>s,-127,127)

def gelu_q(x):
    i=(x>>4)+128;fr=x&15;G=np.array(GELU,np.int64)
    ic=np.clip(i,0,255);lo=G[ic];hi=G[ic+1]
    y=lo+(((hi-lo)*fr+8)>>4)
    return np.where(i<0,0,np.where(i>255,x,y))

class IntModel:
    def __init__(s,Q):
        s.Q=Q;c=Q['cfg'];s.d,s.h,s.L=c['d'],c['heads'],c['layers'];s.hd=s.d//s.h
        s.EXP=np.array(EXP,np.int64)
    def reset(s,B):
        s.K=[np.zeros((B,0,s.d),np.int64) for _ in range(s.L)];s.V=[np.zeros((B,0,s.d),np.int64) for _ in range(s.L)]
    def step(s,tok,pos):
        Q=s.Q;h=Q['wte'][tok]+Q['wpe'][pos];B=len(tok)
        for l,lay in enumerate(Q['layers']):
            qkv=linear(ln_q(h),lay['qkv']);q,k,v=qkv[:,:s.d],qkv[:,s.d:2*s.d],qkv[:,2*s.d:]
            ks=k>>3;chk(ks,16,'k cache');chk(v,16,'v cache')
            s.K[l]=np.concatenate([s.K[l],ks[:,None]],1);s.V[l]=np.concatenate([s.V[l],v[:,None]],1)
            qs=q>>3;o=np.zeros((B,s.d),np.int64)
            for hh in range(s.h):
                sl=slice(hh*s.hd,(hh+1)*s.hd)
                raw=(s.K[l][:,:,sl]*qs[:,None,sl]).sum(-1);chk(raw,32,'score')
                s8=raw>>4;dd=(s8.max(1,keepdims=True)-s8)>>4
                e=s.EXP[np.minimum(dd,255)];tot=e.sum(1,keepdims=True)
                p=(e*4096+(tot>>1))//tot
                acc=(p[:,:,None]*s.V[l][:,:,sl]).sum(1);chk(acc+2048,32,'attn acc')
                o[:,sl]=(acc+2048)>>12
            h=h+linear(requant(o,lay['s_attn']),lay['proj']);chk(h,32,'residual')
            g=gelu_q(linear(ln_q(h),lay['fc']))
            h=h+linear(requant(g,lay['s_gelu']),lay['fc2']);chk(h,32,'residual')
        logits=linear(ln_q(h),Q['head'])
        return logits.argmax(1)   # numpy argmax returns the first maximum, as the firmware does

def int_eval(Q,cases):
    """Greedy decode every case with the integer model; returns {case: answer_text}."""
    m=IntModel(Q);out={}
    groups={}
    for c in cases: groups.setdefault((len(T.prompt(*c)),len(T.answer(*c))),[]).append(c)
    for (pl,al),cs in groups.items():
        for i in range(0,len(cs),8192):
            ch=cs[i:i+8192];seq=np.array([T.encode(T.prompt(*c)) for c in ch]);m.reset(len(ch));gen=[]
            for pos in range(pl+al-1):
                t=seq[:,pos] if pos<pl else gen[-1]
                nxt=m.step(t,pos)
                if pos>=pl-1: gen.append(nxt)
            for j,c in enumerate(ch): out[c]=''.join(T.VOCAB[g[j]] for g in gen)
    return out

# ---------------- export ----------------
def c_array(name,ctype,vals,per=24):
    vals=[int(v) for v in np.asarray(vals).reshape(-1)]
    lines=[','.join(str(v) for v in vals[i:i+per]) for i in range(0,len(vals),per)]
    return f'const {ctype} {name}[{len(vals)}] __attribute__((aligned(4)))={{\n'+',\n'.join(lines)+'};\n'

def export(Q,outdir,meta):
    c=Q['cfg'];o=['/* GENERATED by gpt/quantize.py - INT8 tiny GPT-2 calculator model. Do not edit. */','#include "gpt_model.h"']
    h=['/* GENERATED by gpt/quantize.py */','#ifndef GPT_MODEL_H','#define GPT_MODEL_H','#include <stdint.h>',
       f'#define GPT_D {c["d"]}',f'#define GPT_HEADS {c["heads"]}',f'#define GPT_LAYERS {c["layers"]}',f'#define GPT_FF {c["ff"]}',
       f'#define GPT_CTX {c["ctx"]}',f'#define GPT_VOCAB {c["vocab"]}',f'#define GPT_SH {SH}',f'#define GPT_MODEL_SHA "{meta["sha"][:16]}"',
       f'#define GPT_PARAMS {meta["params"]}']
    o.append(c_array('gpt_wte','int16_t',Q['wte']));h.append(f'extern const int16_t gpt_wte[{Q["wte"].size}];')
    o.append(c_array('gpt_wpe','int16_t',Q['wpe']));h.append(f'extern const int16_t gpt_wpe[{Q["wpe"].size}];')
    def lin(name,q):
        o.append(c_array(name+'_W','int8_t',q['W']));o.append(c_array(name+'_M','int32_t',q['M']));o.append(c_array(name+'_b','int32_t',q['b']))
        n,k=q['W'].shape;h.append(f'extern const int8_t {name}_W[{n*k}];extern const int32_t {name}_M[{n}],{name}_b[{n}];')
    for l,lay in enumerate(Q['layers']):
        for t in ('qkv','proj','fc','fc2'): lin(f'gpt_l{l}_{t}',lay[t])
    lin('gpt_head',Q['head'])
    o.append('const uint8_t gpt_s_attn[GPT_LAYERS]={'+','.join(str(l['s_attn']) for l in Q['layers'])+'};')
    o.append('const uint8_t gpt_s_gelu[GPT_LAYERS]={'+','.join(str(l['s_gelu']) for l in Q['layers'])+'};')
    o.append(c_array('gpt_exp','uint16_t',EXP));o.append(c_array('gpt_gelu','int16_t',GELU))
    h+=['extern const uint8_t gpt_s_attn[GPT_LAYERS],gpt_s_gelu[GPT_LAYERS];','extern const uint16_t gpt_exp[256];','extern const int16_t gpt_gelu[257];','#endif','']
    Path(outdir,'gpt_weights.c').write_text('\n'.join(o)+'\n');Path(outdir,'gpt_model.h').write_text('\n'.join(h))

def save_q(Q,path):
    flat={'cfg':json.dumps(Q['cfg']),'wte':Q['wte'],'wpe':Q['wpe'],'s_attn':np.array([l['s_attn'] for l in Q['layers']]),'s_gelu':np.array([l['s_gelu'] for l in Q['layers']])}
    for l,lay in enumerate(Q['layers']):
        for t in ('qkv','proj','fc','fc2'):
            for k in 'WMb': flat[f'l{l}_{t}_{k}']=lay[t][k]
    for k in 'WMb': flat[f'head_{k}']=Q['head'][k]
    np.savez(path,**flat)

def load_q(path):
    z=np.load(path);cfg=json.loads(str(z['cfg']));Q={'cfg':cfg,'wte':z['wte'],'wpe':z['wpe'],'layers':[]}
    for l in range(cfg['layers']):
        lay={t:{k:z[f'l{l}_{t}_{k}'].astype(np.int64) if k!='W' else z[f'l{l}_{t}_{k}'] for k in 'WMb'} for t in ('qkv','proj','fc','fc2')}
        lay['s_attn']=int(z['s_attn'][l]);lay['s_gelu']=int(z['s_gelu'][l]);Q['layers'].append(lay)
    Q['head']={k:z[f'head_{k}'].astype(np.int64) if k!='W' else z[f'head_{k}'] for k in 'WMb'}
    return Q

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('--out',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    z=np.load(a.model);P={k:z[k].astype(np.float64) for k in z.files if not k.startswith('cfg_')}
    cfg={k[4:]:int(z[k]) for k in z.files if k.startswith('cfg_')}
    cases=list(T.all_cases())
    # calibration: max |attn out| and |gelu out| per layer over every supported input (teacher-forced)
    calib=[[0,0] for _ in range(cfg['layers'])];fl_wrong=0
    for i in range(0,len(cases),8192):
        ch=cases[i:i+8192];L=max(len(T.prompt(*c))+len(T.answer(*c)) for c in ch)
        seq=np.full((len(ch),L),T.PAD);
        for j,c in enumerate(ch):s=T.encode(T.prompt(*c)+T.answer(*c));seq[j,:len(s)]=s
        y,st=float_forward(P,cfg,seq[:,:-1])
        for l,(ao,go,_) in enumerate(st): calib[l][0]=max(calib[l][0],ao);calib[l][1]=max(calib[l][1],go)
        for j,c in enumerate(ch):     # teacher-forced float accuracy on answer tokens
            pl=len(T.prompt(*c));al=len(T.answer(*c))
            if list(y[j,pl-1:pl-1+al].argmax(-1))!=T.encode(T.answer(*c)): fl_wrong+=1
    Q=quantize(P,cfg,calib)
    nparams=int(sum(np.size(z[k]) for k in z.files if not k.startswith('cfg_')))
    save_q(Q,out/'model-int8.npz')
    sha=hashlib.sha256(Path(out/'model-int8.npz').read_bytes()).hexdigest()
    res=int_eval(Q,cases)
    wrong={}
    for c,txt in res.items():
        if txt!=T.answer(*c): wrong.setdefault(c[0],[]).append(c)
    per_op={op:{'cases':sum(1 for c in cases if c[0]==op),'wrong':len(wrong.get(op,[]))} for op in T.OPS}
    # End-to-end compositions exactly as the firmware performs them, using the INT8 model's answers.
    g=lambda op,x,y: T.decode_answer(op,res[(op,x,y)]) if (op,x,y) in res else None   # off-domain = failure
    mul_bad=[(a,b) for a in range(256) for b in range(256) if T.mul_chain(a,b,g)!=a*b]
    nxt={a:g('P',a,0) for a in range(256)}
    def primes_between(lo,hi):
        out=[];x=lo-1 if lo>0 else 0
        while True:
            p=nxt.get(x)
            if p is None or p>hi or p<=x: return out
            out.append(p);x=p
    pb_bad=sum(1 for lo in range(256) for hi in range(lo,256) if primes_between(lo,hi)!=[n for n in range(lo,hi+1) if T.is_prime(n)])
    composite={'multiply_0_255_x_0_255':{'cases':65536,'wrong':len(mul_bad),'examples':mul_bad[:10]},
               'primes_between_all_intervals':{'cases':256*257//2,'wrong':pb_bad}}
    report={'params_float':nparams,'cfg':cfg,'calibration_max':calib,'s_attn':[l['s_attn'] for l in Q['layers']],'s_gelu':[l['s_gelu'] for l in Q['layers']],
            'float_teacher_forced_wrong':fl_wrong,'int8_exhaustive_correct':len(cases)-sum(len(v) for v in wrong.values()),
            'cases':len(cases),'per_op':per_op,'examples_wrong':{op:[list(c) for c in v[:5]] for op,v in wrong.items()},
            'int8_model_sha256':sha,'composite':composite,'provenance':'host numpy integer reference; exhaustive over all supported inputs'}
    (out/'quant-report.json').write_text(json.dumps(report,indent=2)+'\n')
    with open(out/'int-reference-answers.tsv','w') as f:
        for c,txt in res.items(): f.write(f'{c[0]}\t{c[1]}\t{c[2]}\t{txt}\n')
    export(Q,out,{'sha':sha,'params':nparams})
    wbytes=sum(lay[t]['W'].size+8*lay[t]['M'].size for lay in Q['layers'] for t in ('qkv','proj','fc','fc2'))+Q['head']['W'].size+8*Q['head']['M'].size+2*(Q['wte'].size+Q['wpe'].size)
    print(json.dumps({k:report[k] for k in ('float_teacher_forced_wrong','int8_exhaustive_correct','cases','s_attn','s_gelu','composite')}),'\nper op',{k:v['wrong'] for k,v in per_op.items()},'\nexport bytes ~',wbytes)

if __name__=='__main__':main()

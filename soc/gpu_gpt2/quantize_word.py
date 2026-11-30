#!/usr/bin/env python3
"""GPU GPT-2: INT8 quantization + bit-exact integer reference + C export for the word model.

Same integer specification as gpt/quantize.py for LayerNorm, linear layers, attention, GELU and
requantization. Differences (word model, tied embedding kept as ONE int8 table):
  embedding : E_q int8 [V,D] with per-row scale; h = ((E_q[t]*ME[t] + 2^15) >> 16) + wpe[pos]
  final LN  : n = ln_q(h) (1/32 LSB); u = ((n*G + 2^7) >> 8) + B  (gamma, beta of ln_f, Q.8)
  head      : u_q = requant(u, s_head); logit[v] = ((sum E_q[v]*u_q) * MH[v] + 2^23) >> 24
Suggestions only need the ranking of logits (ties -> lower token id).
Outputs: gpu_model.h, gpu_weights.c (weights + vocabulary strings), int-reference vectors for the
native C test, quant-report.json (float vs INT8 accuracy on held-out text)."""
import argparse,json,math,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt'))
import quantize as Q   # shared integer primitives (ln_q, linear, requant, gelu_q, EXP, GELU, chk, rnd ...)

def float_forward(P,cfg,idx):
    d,h,L=cfg['d'],cfg['heads'],cfg['layers'];B,S=idx.shape;hd=d//h
    def ln(x,g,b): m=x.mean(-1,keepdims=True);v=((x-m)**2).mean(-1,keepdims=True);return (x-m)/np.sqrt(v+1e-5)*g+b
    x=P['wte.weight'][idx]+P['wpe.weight'][:S];mask=np.triu(np.full((S,S),-np.inf),1);st=[]
    for l in range(L):
        p=lambda n:P[f'blocks.{l}.{n}']
        q,k,v=np.split(ln(x,p('ln1.weight'),p('ln1.bias'))@p('qkv.weight').T+p('qkv.bias'),3,-1)
        q=q.reshape(B,S,h,hd).transpose(0,2,1,3);k=k.reshape(B,S,h,hd).transpose(0,2,1,3);v=v.reshape(B,S,h,hd).transpose(0,2,1,3)
        a=q@k.transpose(0,1,3,2)/math.sqrt(hd)+mask;a=np.exp(a-a.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
        o=(a@v).transpose(0,2,1,3).reshape(B,S,d);x=x+o@p('proj.weight').T+p('proj.bias')
        g=Q.gelu(ln(x,p('ln2.weight'),p('ln2.bias'))@p('fc.weight').T+p('fc.bias'));x=x+g@p('fc2.weight').T+p('fc2.bias')
        st.append((np.abs(o).max(),np.abs(g).max()))
    u=ln(x,P['lnf.weight'],P['lnf.bias'])
    return u@P['wte.weight'].T,st,np.abs(u).max()

def quantize(P,cfg,calib,umax):
    Qm={'cfg':cfg,'layers':[]};ln_in=1/32
    for l in range(cfg['layers']):
        p=lambda n:P[f'blocks.{l}.{n}']
        g1,b1,g2,b2=p('ln1.weight'),p('ln1.bias'),p('ln2.weight'),p('ln2.bias')
        sa,sg=Q.shift_for(calib[l][0]),Q.shift_for(calib[l][1])
        Qm['layers'].append({'qkv':Q.quant_linear(p('qkv.weight')*g1[None],p('qkv.bias')+p('qkv.weight')@b1,ln_in),
            'proj':Q.quant_linear(p('proj.weight'),p('proj.bias'),2**sa/256),
            'fc':Q.quant_linear(p('fc.weight')*g2[None],p('fc.bias')+p('fc.weight')@b2,ln_in),
            'fc2':Q.quant_linear(p('fc2.weight'),p('fc2.bias'),2**sg/256),'s_attn':sa,'s_gelu':sg})
    E=P['wte.weight'];sE=np.abs(E).max(1)/127.0;sE[sE==0]=1.0
    Eq=np.clip(Q.rnd(E/sE[:,None]),-127,127).astype(np.int8)
    s_head=Q.shift_for(umax)
    Qm['E']=Eq;Qm['ME']=Q.chk(Q.rnd(sE*256*2**16),32,'ME');Qm['MH']=Q.chk(Q.rnd(sE*(2**s_head/256)*256*2**24),32,'MH')
    Qm['G']=Q.chk(Q.rnd(P['lnf.weight']*256/32*2**8),16,'G');Qm['Bf']=Q.chk(Q.rnd(P['lnf.bias']*256),32,'Bf')
    Qm['s_head']=s_head;Qm['wpe']=Q.chk(Q.rnd(P['wpe.weight']*256),16,'wpe')
    return Qm

class WordInt:
    def __init__(s,Qm):
        s.Q=Qm;c=Qm['cfg'];s.d,s.h,s.L=c['d'],c['heads'],c['layers'];s.hd=s.d//s.h;s.EXP=np.array(Q.EXP,np.int64)
        s.E=Qm['E'].astype(np.int64)
    def reset(s,B): s.K=[np.zeros((B,0,s.d),np.int64) for _ in range(s.L)];s.V=[np.zeros((B,0,s.d),np.int64) for _ in range(s.L)]
    def step(s,tok,pos):
        Qm=s.Q;h=((s.E[tok]*Qm['ME'][tok][:,None]+2**15)>>16)+Qm['wpe'][pos];Q.chk(h,32,'embed');B=len(tok)
        for l,lay in enumerate(Qm['layers']):
            qkv=Q.linear(Q.ln_q(h),lay['qkv']);q,k,v=qkv[:,:s.d],qkv[:,s.d:2*s.d],qkv[:,2*s.d:]
            ks=k>>3;Q.chk(ks,16,'k cache');Q.chk(v,16,'v cache')
            s.K[l]=np.concatenate([s.K[l],ks[:,None]],1);s.V[l]=np.concatenate([s.V[l],v[:,None]],1)
            qs=q>>3;o=np.zeros((B,s.d),np.int64)
            for hh in range(s.h):
                sl=slice(hh*s.hd,(hh+1)*s.hd);raw=(s.K[l][:,:,sl]*qs[:,None,sl]).sum(-1);Q.chk(raw,32,'score')
                s8=raw>>4;dd=(s8.max(1,keepdims=True)-s8)>>4;e=s.EXP[np.minimum(dd,255)];tot=e.sum(1,keepdims=True)
                p=(e*4096+(tot>>1))//tot;acc=(p[:,:,None]*s.V[l][:,:,sl]).sum(1);Q.chk(acc+2048,32,'attn');o[:,sl]=(acc+2048)>>12
            h=h+Q.linear(Q.requant(o,lay['s_attn']),lay['proj']);Q.chk(h,32,'res')
            h=h+Q.linear(Q.requant(Q.gelu_q(Q.linear(Q.ln_q(h),lay['fc'])),lay['s_gelu']),lay['fc2']);Q.chk(h,32,'res')
        n=Q.ln_q(h);u=((n*Qm['G']+128)>>8)+Qm['Bf'];Q.chk(u,32,'u')
        acc=Q.requant(u,Qm['s_head'])@s.E.T;Q.chk(acc,32,'head acc')
        lg=(acc*Qm['MH']+2**23)>>24;Q.chk(lg,32,'logit')
        return lg

def top3(lg):  # ties -> lower id (stable sort on -logit)
    return np.argsort(-lg,axis=-1,kind='stable')[...,:3]

def c_arr(name,ctype,vals): return Q.c_array(name,ctype,vals)

def export(Qm,vocab,out,meta,ref_seqs,ref_top):
    c=Qm['cfg'];o=['/* GENERATED by gpu_gpt2/quantize_word.py - GPU GPT-2 INT8 word model. Do not edit. */','#include "gpu_model.h"']
    h=['/* GENERATED */','#ifndef GPU_MODEL_H','#define GPU_MODEL_H','#include <stdint.h>',
       f'#define GPT_D {c["d"]}',f'#define GPT_HEADS {c["heads"]}',f'#define GPT_LAYERS {c["layers"]}',f'#define GPT_FF {c["ff"]}',
       f'#define GPT_CTX {c["ctx"]}',f'#define GPT_VOCAB {c["vocab"]}',f'#define GPT_SH {Q.SH}',f'#define GPT_S_HEAD {Qm["s_head"]}',
       f'#define GPT_MODEL_SHA "{meta["sha"][:16]}"',f'#define GPT_PARAMS {meta["params"]}',
       'typedef struct { const int8_t *W; const int32_t *M,*b; } gpt_lin_t;',
       'typedef struct { gpt_lin_t qkv,proj,fc,fc2; uint8_t s_attn,s_gelu; } gpt_layer_t;',
       'extern const gpt_layer_t gpt_layer[GPT_LAYERS];']
    for l,lay in enumerate(Qm['layers']):
        for t in ('qkv','proj','fc','fc2'):
            q=lay[t];o+= [c_arr(f'l{l}_{t}_W','int8_t',q['W']),c_arr(f'l{l}_{t}_M','int32_t',q['M']),c_arr(f'l{l}_{t}_b','int32_t',q['b'])]
    o.append('const gpt_layer_t gpt_layer[GPT_LAYERS]={'+','.join(
        '{'+','.join(f'{{l{l}_{t}_W,l{l}_{t}_M,l{l}_{t}_b}}' for t in ('qkv','proj','fc','fc2'))+f",{lay['s_attn']},{lay['s_gelu']}}}" for l,lay in enumerate(Qm['layers']))+'};')
    for name,ct,key in (('gpt_E','int8_t','E'),('gpt_ME','int32_t','ME'),('gpt_MH','int32_t','MH'),('gpt_G','int16_t','G'),('gpt_Bf','int32_t','Bf'),('gpt_wpe','int16_t','wpe')):
        o.append(c_arr(name,ct,Qm[key]));h.append(f'extern const {ct} {name}[{np.size(Qm[key])}];')
    o.append(c_arr('gpt_exp','uint16_t',Q.EXP));o.append(c_arr('gpt_gelu','int16_t',Q.GELU))
    h+=['extern const uint16_t gpt_exp[256];','extern const int16_t gpt_gelu[257];']
    blob=b''.join(w.encode()+b'\0' for w in vocab);offs=[];p=0
    for w in vocab: offs.append(p);p+=len(w)+1
    o.append('const char gpt_vocab_text['+str(len(blob))+']={'+','.join(str(b) for b in blob)+'};')
    o.append(c_arr('gpt_vocab_off','uint16_t',offs))
    h+=[f'extern const char gpt_vocab_text[{len(blob)}];',f'extern const uint16_t gpt_vocab_off[{len(vocab)}];','#endif','']
    Path(out,'gpu_weights.c').write_text('\n'.join(o)+'\n');Path(out,'gpu_model.h').write_text('\n'.join(h))
    with open(Path(out,'int-reference-top3.txt'),'w') as f:   # for the native C test: tokens then per-step top-3
        for seq,tp in zip(ref_seqs,ref_top):
            f.write(' '.join(map(str,seq))+' | '+' '.join(f'{a},{b},{c}' for a,b,c in tp)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('run');ap.add_argument('--out',required=True);ap.add_argument('--windows',type=int,default=2000)
    a=ap.parse_args();run=Path(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    z=np.load(run/'model.npz');P={k:z[k].astype(np.float64) for k in z.files if not k.startswith('cfg_')}
    cfg={k[4:]:int(z[k]) for k in z.files if k.startswith('cfg_')};vocab=json.loads((run/'vocab.json').read_text())
    ev=np.load(run/'eval_tokens.npy');L=cfg['ctx'];r=np.random.default_rng(7)
    starts=np.minimum(r.integers(0,len(ev)-L-1,a.windows),len(ev)-L-1)
    X=np.stack([ev[i:i+L] for i in starts]);Y=np.stack([ev[i+1:i+L+1] for i in starts])
    lgf,st,umax=float_forward(P,cfg,X);calib=[[s[0],s[1]] for s in st]
    Qm=quantize(P,cfg,calib,umax)
    m=WordInt(Qm);m.reset(len(X));lgi=np.stack([m.step(X[:,t],t) for t in range(L)],1)
    tf,ti=top3(lgf),top3(lgi);y3=Y[...,None];known=(Y!=1)&(Y!=0)
    def acc(t,mask=None):
        h1=(t[...,:1]==y3).any(-1);h3=(t==y3).any(-1)
        if mask is not None: h1,h3=h1[mask],h3[mask]
        return float(h1.mean()),float(h3.mean())
    f1,f3=acc(tf);i1,i3=acc(ti);fk1,fk3=acc(tf,known);ik1,ik3=acc(ti,known)
    same_top1=float((tf[...,0]==ti[...,0]).mean());same_set=float((np.sort(tf,-1)==np.sort(ti,-1)).all(-1).mean())
    nparams=int(sum(np.size(z[k]) for k in z.files if not k.startswith('cfg_')))
    flat={'E':Qm['E'],'ME':Qm['ME'],'MH':Qm['MH'],'G':Qm['G'],'Bf':Qm['Bf'],'wpe':Qm['wpe']}
    for l,lay in enumerate(Qm['layers']):
        for t in ('qkv','proj','fc','fc2'):
            for k in 'WMb': flat[f'l{l}_{t}_{k}']=lay[t][k]
    np.savez(out/'model-int8.npz',**flat);sha=hashlib.sha256((out/'model-int8.npz').read_bytes()).hexdigest()
    ref_seqs=X[:64].tolist();ref_top=ti[:64].tolist()
    export(Qm,vocab,out,{'sha':sha,'params':nparams},ref_seqs,ref_top)
    wbytes=sum(lay[t]['W'].size+8*lay[t]['M'].size for lay in Qm['layers'] for t in ('qkv','proj','fc','fc2'))+Qm['E'].size+8*len(vocab)+2*Qm['wpe'].size+6*cfg['d']
    rep={'cfg':cfg,'params':nparams,'windows':int(len(X)),'positions':int(X.size),'s_head':Qm['s_head'],'calib':calib,
         'float':{'top1':f1,'top3':f3,'top1_known_target':fk1,'top3_known_target':fk3},
         'int8':{'top1':i1,'top3':i3,'top1_known_target':ik1,'top3_known_target':ik3},
         'int8_vs_float_same_top1':same_top1,'int8_vs_float_same_top3_set':same_set,'export_weight_bytes':int(wbytes),
         'int8_model_sha256':sha,'provenance':'host numpy; held-out TinyStories windows (story-level split)'}
    (out/'quant-report.json').write_text(json.dumps(rep,indent=2)+'\n')
    print(json.dumps({k:rep[k] for k in ('float','int8','int8_vs_float_same_top1','int8_vs_float_same_top3_set','export_weight_bytes','s_head')}))

if __name__=='__main__':main()

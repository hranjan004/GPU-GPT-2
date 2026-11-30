#!/usr/bin/env python3
"""Like-for-like accuracy of the v1 word model (768 words, TinyStories only) on the v2 held-out story and
SODA dialogue windows. v2 tokens are mapped to v1 words (words outside v1's vocabulary become <unk>);
a hit counts only when the real word is among the 3 suggestions (predicting <unk> earns nothing).
Run from soc/: python scripts/compare_v1_v2.py"""
import json,sys,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'gpu_gpt2'));sys.path.insert(0,str(R/'gpt'))
from quantize_word import float_forward,top3
v2=json.load(open(R/'gpu_gpt2/out-v2/vocab.json'));run=R/'gpu_gpt2/runs/A-v768-L1-ff128'
z=np.load(run/'model.npz');P={k:z[k].astype(np.float64) for k in z.files if not k.startswith('cfg_')}
cfg={k[4:]:int(z[k]) for k in z.files if k.startswith('cfg_')};v1=json.load(open(run/'vocab.json'));idx={w:i for i,w in enumerate(v1)}
m=np.array([idx.get(w,1) for w in v2]);m[0]=0
for name,seed in (('story',11),('dialog',12)):
    ev2=np.load(R/f'gpu_gpt2/out-v2/eval_{name}.npy');ev=m[ev2];L=16;r=np.random.default_rng(seed);st=r.integers(0,len(ev)-L-1,1500)
    X=np.stack([ev[i:i+L] for i in st]);Y=np.stack([ev[i+1:i+L+1] for i in st]);Y2=np.stack([ev2[i+1:i+L+1] for i in st])
    t=top3(float_forward(P,cfg,X)[0]);hit=(t==Y[...,None]).any(-1);known=(Y2!=1)&(Y2!=0);real=hit&(Y!=1)
    print(f'v1 {name}: top-3 real-word hits {real[known].mean():.4f} on v2-known targets (v1 vocabulary covers {(Y[known]!=1).mean():.4f} of them)')
d=json.load(open(R/'gpu_gpt2/q4-v2/quant-report.json'))
for name in ('story','dialog'): print(f"v2 {name}: top-3 {d[name]['int4']['top3_known']:.4f} on known targets (INT4 integer reference, same windows)")

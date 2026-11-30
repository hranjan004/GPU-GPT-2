#!/usr/bin/env python3
"""Train a tiny GPT-2-architecture decoder on the calculator tasks (host only).

Architecture = GPT-2 block structure at toy size: learned token + position embeddings,
pre-LayerNorm blocks (causal multi-head self-attention, GELU(tanh) MLP), final LayerNorm,
output head tied to the token embedding. Loss on answer tokens only (teacher forcing).
Writes model.npz (float weights) and train-log.json. Exhaustive evaluation over all 140,544
supported inputs with greedy decoding.
"""
import argparse,json,math,time,random,sys
from pathlib import Path
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tasks as T

class Block(nn.Module):
    def __init__(s,d,h,ff):
        super().__init__();s.h=h
        s.ln1=nn.LayerNorm(d);s.qkv=nn.Linear(d,3*d);s.proj=nn.Linear(d,d)
        s.ln2=nn.LayerNorm(d);s.fc=nn.Linear(d,ff);s.fc2=nn.Linear(ff,d)
    def forward(s,x):
        B,L,D=x.shape;hd=D//s.h
        q,k,v=s.qkv(s.ln1(x)).split(D,dim=2)
        q=q.view(B,L,s.h,hd).transpose(1,2);k=k.view(B,L,s.h,hd).transpose(1,2);v=v.view(B,L,s.h,hd).transpose(1,2)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+s.proj(a.transpose(1,2).reshape(B,L,D))
        return x+s.fc2(F.gelu(s.fc(s.ln2(x)),approximate='tanh'))

class GPT(nn.Module):
    def __init__(s,V,ctx,d,h,L,ff):
        super().__init__()
        s.wte=nn.Embedding(V,d);s.wpe=nn.Embedding(ctx,d)
        s.blocks=nn.ModuleList(Block(d,h,ff) for _ in range(L));s.lnf=nn.LayerNorm(d)
        s.apply(s._init)
    def _init(s,m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,0,0.02)
        if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(s,idx):
        x=s.wte(idx)+s.wpe(torch.arange(idx.shape[1],device=idx.device))
        for b in s.blocks:x=b(x)
        return s.lnf(x)@s.wte.weight.T

def encode_rows(cases):
    X=np.full((len(cases),T.CTX),T.PAD,np.int64);Y=np.full((len(cases),T.CTX),-100,np.int64)
    for i,(op,a,b) in enumerate(cases):
        p=T.encode(T.prompt(op,a,b));r=T.encode(T.answer(op,a,b));s=p+r
        X[i,:len(s)-1]=s[:-1];Y[i,len(p)-1:len(s)-1]=r
    return torch.tensor(X),torch.tensor(Y)

def random_adds(rng,n):
    out=[]
    for _ in range(n):
        x=int(rng.integers(0,10**int(rng.integers(1,6))));y=int(rng.integers(0,max(1,100000-x)))
        out.append(('+',x,min(y,99999-x)))
    return out

def build_tensors():
    cases=list(T.all_cases())
    X=np.full((len(cases),T.CTX),T.PAD,np.int64);Y=np.full((len(cases),T.CTX),-100,np.int64)
    op_of=np.zeros(len(cases),np.int64)
    for i,(op,a,b) in enumerate(cases):
        p=T.encode(T.prompt(op,a,b));r=T.encode(T.answer(op,a,b));s=p+r
        X[i,:len(s)-1]=s[:-1]
        Y[i,len(p)-1:len(s)-1]=r            # predict answer tokens only
        op_of[i]=T.OPS.index(op)
    return cases,torch.tensor(X),torch.tensor(Y),op_of

@torch.no_grad()
def exhaustive_eval(model,cases,dev,bs=4096):
    model.eval();wrong={}
    for i in range(0,len(cases),bs):
        chunk=cases[i:i+bs]
        groups={}
        for c in chunk: groups.setdefault((len(T.prompt(*c)),len(T.answer(*c))),[]).append(c)
        for (pl,al),cs in groups.items():
            seq=torch.tensor([T.encode(T.prompt(*c)) for c in cs],device=dev)
            for _ in range(al):
                nxt=model(seq)[:,-1].argmax(-1,keepdim=True);seq=torch.cat([seq,nxt],1)
            for c,row in zip(cs,seq[:,pl:].tolist()):
                if ''.join(T.VOCAB[t] for t in row)!=T.answer(*c): wrong.setdefault(c[0],[]).append(c)
    model.train()
    return wrong

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--d',type=int,default=64);ap.add_argument('--heads',type=int,default=4)
    ap.add_argument('--layers',type=int,default=2);ap.add_argument('--ff',type=int,default=128)
    ap.add_argument('--steps',type=int,default=30000);ap.add_argument('--bs',type=int,default=512)
    ap.add_argument('--lr',type=float,default=3e-3);ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--out',default='out');ap.add_argument('--eval-every',type=int,default=5000)
    a=ap.parse_args()
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    torch.set_num_threads(8)
    dev='cpu'
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cases,X,Y,op_of=build_tensors()
    # Sample by operation so small unary tasks are not swamped by 65,536-case add/sub.
    w_op=np.array([5,3,1.5,1,1,1.5,0.5,0.5],float);w=w_op[op_of]/np.bincount(op_of)[op_of];w/=w.sum()
    model=GPT(len(T.VOCAB),T.CTX,a.d,a.heads,a.layers,a.ff).to(dev)
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01,betas=(0.9,0.98))
    log={'args':vars(a),'params':nparam,'cases':len(cases),'evals':[]}
    print(f'params {nparam}  cases {len(cases)}',flush=True)
    t0=time.time();rng=np.random.default_rng(a.seed)
    for step in range(1,a.steps+1):
        lr=a.lr*min(1,step/500)*0.5*(1+math.cos(math.pi*step/a.steps))
        for g in opt.param_groups:g['lr']=lr
        ix=torch.from_numpy(rng.choice(len(cases),a.bs-a.bs//8,p=w))
        Xr,Yr=encode_rows(random_adds(rng,a.bs//8))          # generalization: random 5-digit sums
        xb=torch.cat([X[ix],Xr]);yb=torch.cat([Y[ix],Yr])
        logits=model(xb);loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),yb.reshape(-1),ignore_index=-100)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%500==0:print(f'step {step} loss {loss.item():.4f} lr {lr:.2e} {time.time()-t0:.0f}s',flush=True)
        if step%a.eval_every==0 or step==a.steps:
            wrong=exhaustive_eval(model,cases,dev)
            per={op:len(v) for op,v in wrong.items()};tot=sum(per.values())
            print(f'  exhaustive: {len(cases)-tot}/{len(cases)} correct; wrong by op {per}',flush=True)
            log['evals'].append({'step':step,'loss':loss.item(),'correct':len(cases)-tot,'wrong_by_op':per,'seconds':time.time()-t0})
    sd={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
    np.savez(out/'model.npz',**sd,**{'cfg_'+k:np.array(v) for k,v in dict(d=a.d,heads=a.heads,layers=a.layers,ff=a.ff,ctx=T.CTX,vocab=len(T.VOCAB)).items()})
    (out/'train-log.json').write_text(json.dumps(log,indent=2)+'\n')
    print('saved',out/'model.npz')

if __name__=='__main__':main()

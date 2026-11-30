#!/usr/bin/env python3
"""GPU GPT-2 v2 training: more stories + everyday conversations, INT4 quantization-aware fine-tuning.

Corpora: TinyStories V2 (GPT-4) train subset + SODA dialogues (allenai/soda, CC BY 4.0). Text is
lowercased into words (with contractions) and . , ! ? tokens. Vocabulary = specials + most frequent
words with conversation counts weighted x2 so everyday conversational words are included.
Training windows are drawn 50/50 from stories and dialogues (each document starts with <bos>).
After float training, --qat-steps fine-tunes with INT4 fake quantization that matches deployment:
per-row symmetric INT4 (+-7) of (W * LN gamma) for qkv/fc, of W for proj/fc2, and of the tied
embedding E (used for input and output). LayerNorm beta is folded into the bias as on the board."""
import argparse,json,math,re,sys,time,os
from collections import Counter
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt'))
from train import GPT
SPECIALS=['<bos>','<unk>','.',',','!','?']
WORD=re.compile(r"[a-z]+(?:'[a-z]+)?|[.,!?]")

def story_docs(path,max_docs):
    out=[]
    for s in Path(path).read_text(errors='ignore').split('<|endoftext|>'):
        t=WORD.findall(s.lower())
        if len(t)>=8: out.append(t)
        if len(out)>=max_docs: break
    return out
def dialog_docs(path,max_docs):
    import pyarrow.parquet as pq
    col=pq.read_table(path,columns=['dialogue']).column('dialogue').to_pylist()
    out=[]
    for d in col[:max_docs]:
        t=WORD.findall(' '.join(d).lower())
        if len(t)>=8: out.append(t)
    return out

def fq(w,dim=1):
    """per-row symmetric INT4 fake quantization (STE)"""
    s=w.detach().abs().amax(dim=dim,keepdim=True).clamp(min=1e-8)/7.0
    q=torch.clamp(torch.round(w/s),-7,7)*s
    return w+(q-w).detach()

def qat_forward(m,idx):
    E=fq(m.wte.weight)
    x=E[idx]+m.wpe(torch.arange(idx.shape[1],device=idx.device))
    def ln_lin(x,ln,lin):
        xn=F.layer_norm(x,(x.shape[-1],),eps=ln.eps)
        W=fq(lin.weight*ln.weight[None,:]);b=lin.bias+lin.weight@ln.bias
        return xn@W.T+b
    for blk in m.blocks:
        B,L,D=x.shape;hd=D//blk.h
        q,k,v=ln_lin(x,blk.ln1,blk.qkv).split(D,dim=2)
        q=q.view(B,L,blk.h,hd).transpose(1,2);k=k.view(B,L,blk.h,hd).transpose(1,2);v=v.view(B,L,blk.h,hd).transpose(1,2)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,L,D)
        x=x+a@fq(blk.proj.weight).T+blk.proj.bias
        h=F.gelu(ln_lin(x,blk.ln2,blk.fc),approximate='tanh')
        x=x+h@fq(blk.fc2.weight).T+blk.fc2.bias
    return m.lnf(x)@E.T

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stories',required=True);ap.add_argument('--dialogs',required=True)
    ap.add_argument('--max-stories',type=int,default=400000);ap.add_argument('--max-dialogs',type=int,default=440000)
    ap.add_argument('--vocab',type=int,default=1024);ap.add_argument('--ctx',type=int,default=16)
    ap.add_argument('--d',type=int,default=64);ap.add_argument('--heads',type=int,default=4);ap.add_argument('--layers',type=int,default=2)
    ap.add_argument('--ff',type=int,default=128);ap.add_argument('--steps',type=int,default=40000);ap.add_argument('--qat-steps',type=int,default=8000)
    ap.add_argument('--bs',type=int,default=256);ap.add_argument('--lr',type=float,default=3e-3);ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--out',required=True)
    a=ap.parse_args();torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    torch.set_num_threads(int(os.environ.get('THREADS','8')));out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    t0=time.time();S=story_docs(a.stories,a.max_stories);Dg=dialog_docs(a.dialogs,a.max_dialogs)
    print(f'docs: stories {len(S)} dialogs {len(Dg)} ({time.time()-t0:.0f}s)',flush=True)
    def split(docs): n=max(1,len(docs)//50); return docs[:-n],docs[-n:]
    S_tr,S_ev=split(S);D_tr,D_ev=split(Dg)
    cnt=Counter()
    for d in S_tr: cnt.update(d)
    dc=Counter()
    for d in D_tr: dc.update(d)
    for w,c in dc.items(): cnt[w]+=2*c
    for s in SPECIALS: cnt.pop(s,None)
    vocab=SPECIALS+[w for w,_ in cnt.most_common(a.vocab-len(SPECIALS))];idx={w:i for i,w in enumerate(vocab)}
    def enc(docs):
        n=sum(len(d)+1 for d in docs);arr=np.empty(n,np.int16);st=np.empty(len(docs),np.int64);p=0
        for i,d in enumerate(docs):
            st[i]=p;arr[p]=0;arr[p+1:p+1+len(d)]=[idx.get(w,1) for w in d];p+=len(d)+1
        return arr,st
    streams={k:enc(v) for k,v in (('story_tr',S_tr),('dialog_tr',D_tr),('story_ev',S_ev),('dialog_ev',D_ev))}
    cov={k:float((v[0]!=1).mean()) for k,v in streams.items()}
    print('tokens',{k:len(v[0]) for k,v in streams.items()},'coverage',{k:round(c,4) for k,c in cov.items()},flush=True)
    L=a.ctx
    def batch(names,bs,r=rng):
        xs=[];ys=[]
        for j in range(bs):
            arr,st=streams[names[j%len(names)]]
            s=int(r.choice(st)) if r.random()<0.5 else int(r.integers(0,len(arr)-L-1));s=min(s,len(arr)-L-1)
            xs.append(arr[s:s+L]);ys.append(arr[s+1:s+L+1])
        return torch.from_numpy(np.stack(xs).astype(np.int64)),torch.from_numpy(np.stack(ys).astype(np.int64))
    model=GPT(len(vocab),L,a.d,a.heads,a.layers,a.ff);nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01,betas=(0.9,0.98))
    evr=np.random.default_rng(123);EV={k:batch([k],4000,evr) for k in ('story_ev','dialog_ev')}
    @torch.no_grad()
    def evaluate(fwd):
        model.eval();res={}
        for k,(x,y) in EV.items():
            lg=fwd(x);top=lg.topk(3,-1).indices;y3=y.unsqueeze(-1)
            res[k]={'ppl':math.exp(F.cross_entropy(lg.reshape(-1,lg.shape[-1]),y.reshape(-1)).item()),
                    'top1':(top[...,:1]==y3).any(-1).float().mean().item(),'top3':(top==y3).any(-1).float().mean().item()}
        model.train();return res
    log={'args':vars(a),'params':nparam,'vocab_size':len(vocab),'coverage':cov,'tokens':{k:len(v[0]) for k,v in streams.items()},'evals':[]}
    print('params',nparam,flush=True);t0=time.time();total=a.steps+a.qat_steps
    for step in range(1,total+1):
        qat=step>a.steps
        if qat: lr=a.lr*0.1*0.5*(1+math.cos(math.pi*(step-a.steps)/max(1,a.qat_steps)))
        else: lr=a.lr*min(1,step/500)*0.5*(1+math.cos(math.pi*step/a.steps))
        for g in opt.param_groups:g['lr']=lr
        x,y=batch(['story_tr','dialog_tr'],a.bs)
        lg=qat_forward(model,x) if qat else model(x)
        loss=F.cross_entropy(lg.reshape(-1,lg.shape[-1]),y.reshape(-1))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%2000==0 or step==total or step==a.steps:
            e={'step':step,'qat':qat,'float':evaluate(model),'int4_fake':evaluate(lambda x:qat_forward(model,x)),'seconds':round(time.time()-t0)}
            log['evals'].append(e)
            print(f"step {step}{' QAT' if qat else ''} loss {loss.item():.3f} | story top3 {e['float']['story_ev']['top3']:.3f} dialog top3 {e['float']['dialog_ev']['top3']:.3f}"
                  f" | INT4 story {e['int4_fake']['story_ev']['top3']:.3f} dialog {e['int4_fake']['dialog_ev']['top3']:.3f} ({e['seconds']}s)",flush=True)
    sd={k:v.detach().numpy() for k,v in model.state_dict().items()}
    np.savez(out/'model.npz',**sd,**{'cfg_'+k:np.array(v) for k,v in dict(d=a.d,heads=a.heads,layers=a.layers,ff=a.ff,ctx=L,vocab=len(vocab)).items()})
    (out/'vocab.json').write_text(json.dumps(vocab));(out/'train-log.json').write_text(json.dumps(log,indent=2)+'\n')
    ev=np.concatenate([streams['story_ev'][0][:200000],streams['dialog_ev'][0][:200000]]).astype(np.int64)
    np.save(out/'eval_tokens.npy',ev);np.save(out/'eval_story.npy',streams['story_ev'][0].astype(np.int64));np.save(out/'eval_dialog.npy',streams['dialog_ev'][0].astype(np.int64))
    print('saved',out)
if __name__=='__main__':main()

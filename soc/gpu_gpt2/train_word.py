#!/usr/bin/env python3
"""GPU GPT-2: train a word-level GPT-2-architecture next-word model for the FPGA text editor.
Same model code as the calculator (gpt/train.py: learned token+position embeddings, pre-LN blocks,
causal multi-head attention, GELU MLP, final LN, output head tied to the token embedding).
Corpus: TinyStories V2 (GPT-4) validation split, lowercase words + . , ! ? ; vocabulary = specials +
most frequent words. Stories are split 95/5 (by story) into train / held-out evaluation."""
import argparse,json,math,re,sys,time
from collections import Counter
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt'))
from train import GPT
SPECIALS=['<bos>','<unk>','.',',','!','?']
WORD=re.compile(r"[a-z]+(?:'[a-z]+)?|[.,!?]")
def stories(path):
    for s in Path(path).read_text(errors='ignore').split('<|endoftext|>'):
        t=WORD.findall(s.lower())
        if len(t)>=8: yield t
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('corpus');ap.add_argument('--vocab',type=int,default=768);ap.add_argument('--ctx',type=int,default=16)
    ap.add_argument('--d',type=int,default=64);ap.add_argument('--heads',type=int,default=4);ap.add_argument('--layers',type=int,default=1)
    ap.add_argument('--ff',type=int,default=128);ap.add_argument('--steps',type=int,default=30000);ap.add_argument('--bs',type=int,default=256)
    ap.add_argument('--lr',type=float,default=3e-3);ap.add_argument('--seed',type=int,default=1);ap.add_argument('--out',required=True)
    a=ap.parse_args();torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    torch.set_num_threads(int(__import__('os').environ.get('THREADS','8')))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    S=list(stories(a.corpus));n_eval=len(S)//20;train_s,eval_s=S[:-n_eval],S[-n_eval:]
    cnt=Counter(w for s in train_s for w in s if w not in SPECIALS)
    vocab=SPECIALS+[w for w,_ in cnt.most_common(a.vocab-len(SPECIALS))];idx={w:i for i,w in enumerate(vocab)}
    def enc(ss):
        ids=[];starts=[]
        for s in ss: starts.append(len(ids));ids.append(0);ids+=[idx.get(w,1) for w in s]
        return np.array(ids,np.int64),np.array(starts)
    tr,tr_st=enc(train_s);ev,ev_st=enc(eval_s)
    cov=float((tr!=1).mean())
    print(f'stories {len(S)} train tokens {len(tr)} eval tokens {len(ev)} vocab {len(vocab)} coverage {cov:.4f}',flush=True)
    L=a.ctx
    def batch(arr,st,bs):
        # half the windows start at a story start (like a fresh document), half anywhere
        s1=rng.choice(st,bs//2);s2=rng.integers(0,len(arr)-L-1,bs-bs//2);s=np.concatenate([s1,s2])
        s=np.minimum(s,len(arr)-L-1);x=np.stack([arr[i:i+L] for i in s]);y=np.stack([arr[i+1:i+L+1] for i in s])
        return torch.from_numpy(x),torch.from_numpy(y)
    model=GPT(len(vocab),L,a.d,a.heads,a.layers,a.ff);nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01,betas=(0.9,0.98))
    @torch.no_grad()
    def evaluate(n=4000):
        model.eval();r=np.random.default_rng(123);s=np.minimum(r.integers(0,len(ev)-L-1,n),len(ev)-L-1)
        x=torch.from_numpy(np.stack([ev[i:i+L] for i in s]));y=torch.from_numpy(np.stack([ev[i+1:i+L+1] for i in s]))
        lg=model(x);loss=F.cross_entropy(lg.reshape(-1,lg.shape[-1]),y.reshape(-1)).item()
        top=lg.topk(3,-1).indices;y3=y.unsqueeze(-1);known=(y!=1)&(y!=0)
        t1=(top[...,:1]==y3).any(-1);t3=(top==y3).any(-1)
        model.train()
        return {'loss':loss,'ppl':math.exp(loss),'top1':t1.float().mean().item(),'top3':t3.float().mean().item(),
                'top1_known':t1[known].float().mean().item(),'top3_known':t3[known].float().mean().item()}
    log={'args':vars(a),'params':nparam,'vocab_size':len(vocab),'train_tokens':len(tr),'eval_tokens':len(ev),'coverage':cov,'evals':[]}
    print('params',nparam,flush=True);t0=time.time()
    for step in range(1,a.steps+1):
        lr=a.lr*min(1,step/500)*0.5*(1+math.cos(math.pi*step/a.steps))
        for g in opt.param_groups:g['lr']=lr
        x,y=batch(tr,tr_st,a.bs);lg=model(x);loss=F.cross_entropy(lg.reshape(-1,lg.shape[-1]),y.reshape(-1))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%1000==0 or step==a.steps:
            e=evaluate();e['step']=step;e['seconds']=round(time.time()-t0);log['evals'].append(e)
            print(f"step {step} train {loss.item():.3f} eval ppl {e['ppl']:.1f} top1 {e['top1']:.3f} top3 {e['top3']:.3f} ({e['seconds']}s)",flush=True)
    sd={k:v.detach().numpy() for k,v in model.state_dict().items()}
    np.savez(out/'model.npz',**sd,**{'cfg_'+k:np.array(v) for k,v in dict(d=a.d,heads=a.heads,layers=a.layers,ff=a.ff,ctx=L,vocab=len(vocab)).items()})
    (out/'vocab.json').write_text(json.dumps(vocab));(out/'train-log.json').write_text(json.dumps(log,indent=2)+'\n')
    np.save(out/'eval_tokens.npy',ev)
    print('saved',out)
if __name__=='__main__':main()

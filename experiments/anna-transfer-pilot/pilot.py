"""Synthetic CPU transfer pilot; not an upstream replication. ANNA equation: https://github.com/the-puzzler/ANNA (Matteo Peluso)."""
import argparse,json,time
import torch
from torch import nn
from torch.nn import functional as F

def align(h,k,random=False):
    z=F.normalize((h-h.mean(0))/h.std(0,unbiased=False).clamp_min(1e-6),dim=1,eps=1e-8)
    with torch.no_grad():
        s=torch.rand(len(z),len(z)) if random else z@z.T
        s.fill_diagonal_(-float('inf')); idx=s.topk(min(k,len(z)-1),dim=1).indices
    return (z[:,None]-z[idx]).square().sum(-1).mean()

def data(task,seed):
    g=torch.Generator().manual_seed(10000+seed)
    if task=='math':
        a,b=torch.meshgrid(torch.arange(31),torch.arange(31),indexing='ij'); a,b=a.flatten(),b.flatten()
        x=torch.cat([F.one_hot(a,31),F.one_hot(b,31)],1).float();y=(a+b)%31;p=torch.randperm(len(y),generator=g)
        return x[p[:480]],y[p[:480]],[(x[p[480:]],y[p[480:]])],31
    train=[];test=[]
    for d in range(8):
        n=384;u,v=(torch.rand(n,2,generator=g)*2-1).T
        y=((torch.sin(9*u+d*.17)*torch.cos(5*v)>0.42) if task=='ink' else ((v-.35*torch.sin(5*u+d*.2)-.1*d).abs()<.18)).long()
        strength=(torch.rand(n,generator=g)*.8+.2) if task=='ink' else .45
        signal=(2*y-1)*strength
        a=signal+torch.randn(n,generator=g)*.65;b=signal*.5+torch.randn(n,generator=g)*.6
        nuisance=(2*y-1)*(1. if d<4 else -1.)+torch.randn(n,generator=g)*.65
        x=torch.stack([a,b,nuisance,u,v,torch.full_like(u,d/7)],1)
        (train if d<4 else test).append((x,y))
    return torch.cat([x for x,y in train]),torch.cat([y for x,y in train]),test,2

class Net(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.a=nn.Linear(d,64);self.b=nn.Linear(64,64);self.c=nn.Linear(64,c)
    def forward(self,x):
        a=F.gelu(self.a(x));b=F.gelu(self.b(a));return self.c(b),a,b

def evaluate(m,sets,c):
    out=[]
    with torch.no_grad():
        for x,y in sets:
            logits,_,h=m(x);p=logits.argmax(1);eig=torch.linalg.eigvalsh(torch.cov(h.T)).clamp_min(0);rank=(eig.sum().square()/eig.square().sum().clamp_min(1e-12)).item()
            tp=((p==1)&(y==1)).sum().item();fp=((p==1)&(y==0)).sum().item();fn=((p==0)&(y==1)).sum().item()
            out.append(dict(accuracy=(p==y).float().mean().item(),f1=2*tp/max(1,2*tp+fp+fn) if c==2 else None,recall=tp/max(1,tp+fn) if c==2 else None,effective_rank=rank))
    return out

def run(t,s,arm,steps):
    x,y,sets,c=data(t,s);torch.manual_seed(s);m=Net(x.shape[1],c);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.03);g=torch.Generator().manual_seed(s+5000);start=time.perf_counter()
    for i in range(steps):
        idx=torch.randint(len(y),(64,),generator=g);logits,a,b=m(x[idx]);loss=F.cross_entropy(logits,y[idx]);w=.3*max(0,min(1,(i-steps*.1)/(steps*.1)))
        if arm!='baseline' and w:loss=loss+w*(align(a,16,arm=='random')+align(b,4,arm=='random'))/2
        opt.zero_grad();loss.backward();opt.step()
    return dict(task=t,seed=s,arm=arm,steps=steps,seconds=time.perf_counter()-start,train=evaluate(m,[(x,y)],c),heldout=evaluate(m,sets,c))

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['math','ink','fault','all'],default='all');p.add_argument('--seeds',type=int,default=8);p.add_argument('--steps',type=int,default=200);p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    assert a.seeds>0 and a.steps>0
    z=torch.tensor([[1.,2.],[1.,2.],[3.,0.],[3.,0.]],requires_grad=True);l=align(z,1);assert l.item()<1e-10;l.backward();assert torch.isfinite(z.grad).all()
    rows=[]
    for t in (['math','ink','fault'] if a.task=='all' else [a.task]):
        for s in range(a.seeds):
            for arm in ['baseline','anna','random']:rows.append(run(t,s,arm,a.steps))
        print(t,flush=True)
    with open(a.out,'w') as f:json.dump({'torch':torch.__version__,'device':'cpu','scope':'synthetic only; equal updates, not equal time','runs':rows},f,indent=2,allow_nan=False)
if __name__=='__main__':main()

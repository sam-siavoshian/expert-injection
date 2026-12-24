"""Solved game: can a network on the expert's real-valued outputs obtain the "even" behaviour?

The paper compares the solved last-layer write for "even" with the exact ceiling of every consumer of the complete
ranking of moves. A reviewer added the baseline that was missing: a network trained on the five real-valued logits and
the legal mask, which is not bounded by the ranking ceiling. This is that check, kept so the number has a source.

    python experiments/63_c4_even_outputs_network.py     ->  results/c4_even_outputs_network.json
"""
import sys, os, json, torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT={}; sys.path.insert(0, ROOT)
from graft import control
from graft.expert import C4Policy
torch.set_num_threads(2); torch.manual_seed(0); t0=time.time()
D=control.load_positions(ROOT); e=C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT,'ckpt','c4_expert.pt'))); e.eval()
with torch.no_grad(): Z=torch.cat([e(D['X'][i:i+8192]) for i in range(0,len(D['X']),8192)])
legal=D['legal']; tr=(D['split']==0).nonzero().squeeze(1); va=(D['split']==1).nonzero().squeeze(1); te=(D['split']==2).nonzero().squeeze(1)
tr=tr[torch.randperm(len(tr),generator=torch.Generator().manual_seed(0))[:60000]]; va=va[:10000]
contested=(D['sets']['win']!=D['sets']['lose']).any(1); te_c=te[contested[te]]; print('test contested',len(te_c), 'expert optimal acc', float(D['sets']['win'][te_c].gather(1,Z[te_c].masked_fill(~legal[te_c],-1e9).argmax(1)[:,None]).mean()))
def acc(idx,z,mode): return float(D['sets'][mode][idx].gather(1,z.masked_fill(~legal[idx],-1e9).argmax(1)[:,None]).double().mean())
feat=lambda idx: torch.cat([Z[idx].masked_fill(~legal[idx],-30.0), legal[idx].float()],1)
mu,sd=feat(tr).mean(0),feat(tr).std(0).clamp(min=1e-6)
for mode in ('even','lose'):
    OUT[mode]=dict(unsteered=acc(te_c,Z[te_c],mode),network_on_logits_and_legal=[]); print(mode,'unsteered',OUT[mode]['unsteered'])
    for seed in (0,1):
        torch.manual_seed(seed); m=nn.Sequential(nn.Linear(10,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,5)); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-4)
        X=(feat(tr)-mu)/sd; T=D['targets'][mode][tr]; L=legal[tr]; ep_n=30; sched=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=ep_n*((len(tr)+255)//256)); best=(-1,None)
        for ep in range(ep_n):
            perm=torch.randperm(len(tr))
            for i in range(0,len(perm),256):
                j=perm[i:i+256]; lp=F.log_softmax(m(X[j]).masked_fill(~L[j],-1e9),1); loss=-(T[j]*lp.clamp(min=-50)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                v=acc(va,m((feat(va)-mu)/sd),mode)
                if v>best[0]: best=(v,acc(te_c,m((feat(te_c)-mu)/sd),mode),ep+1)
        OUT[mode]['network_on_logits_and_legal'].append(dict(seed=seed,val=best[0],test_contested=best[1],epoch=best[2]))
        print(mode,'MLP on the 5 logits + legal mask (outputs only): val(all) %.4f test contested %.4f epoch %d'%best, f'{time.time()-t0:.0f}s',flush=True)
json.dump(OUT,open(os.path.join(ROOT,'results','c4_even_outputs_network.json'),'w'),indent=1)

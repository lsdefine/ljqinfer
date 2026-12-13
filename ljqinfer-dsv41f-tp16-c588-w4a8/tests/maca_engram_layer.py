import sys,json,numpy as np
from contextlib import ExitStack
from model.prefill_swa import SwaBlock
from model.prefill_engram import Engram,metadata,hashes
from model.checkpoint_weights import Checkpoint
from ops.maca import Lane
from ops.maca_collective import Group
from ops.prefill.moe_units import upload
from maca_swa_layer import read,metrics
import layer0_oracle as cpu

def fp(a):return (a.astype('u4')<<16).view('f4')
def test(root):
 w=Checkpoint(root,allow_placeholders=True);tokens=[17,101,83,91];mask=[True,False,True,True];h=cpu.bf(np.random.default_rng(143).normal(size=(4,4,5120)));m=len(tokens);layer=1;mp=metadata('map','<i4');mm=metadata('hash1','<i8');p='layers.1.engram.';rot=metadata('rotation','<f4').reshape(32,32);ids=[];rows=[]
 for i in range(m):
    blocked=False;roll=0;row=[]
    for j in range(4):
        blocked|=i<j or not mask[i-j];roll^=int(mp[2 if blocked else tokens[i-j]])*int(mm[j]);a=8*(j-1)
        if j:row.extend(roll%int(mm[4+a+n])+int(mm[28+a+n]) for n in range(8))
    ids.append(row);part=[]
    for k in row:
        sl=(k,k+1);v=w.tensor(p+'embed.weight',0,rows=sl).reshape(8,32);s=w.tensor(p+'embed.scale',0,rows=sl).reshape(8,1);part.append(cpu.bf(v*np.exp2(s.astype('f4')-127)))
    rows.append(np.stack(part).reshape(6144))
 assert np.array_equal(hashes(layer,tokens,0,mask=mask),ids) and np.array_equal(hashes(layer,tokens[3:],3,tokens[:3],mask[3:],mask[:3]),ids[3:]);x=np.stack(rows);kv=cpu.bf(sum(x[:,r*768:(r+1)*768]@fp(w.tensor(p+'wkv.weight',r)).T for r in range(8)));q=(h.reshape(-1,32)@rot.T).reshape(h.shape);k=kv[:,:20480].reshape(h.shape);weight=fp(w.tensor(p+'k_weight',0))*fp(w.tensor(p+'q_weight',0));dot=(q*weight*k).sum(-1)/np.sqrt((np.mean(q*q,-1)+1e-20)*(np.mean(k*k,-1)+1e-20)*5120);gate=1/(1+np.exp(-np.copysign(np.sqrt(np.maximum(abs(dot),1e-6)),dot)));eh=cpu.bf(h+gate[:,:,None]*kv[:,None,20480:]);pr=np.full((m,4),.25,'f4');cpu.ck=w;cpu.L='layers.1.';cpu.A=cpu.L+'attn.';hist=[];ref=[];routes=[]
 for hh,pp in zip(eh,pr):
    x,pr1,f=cpu.hc(hh,'attn',pp);h1=f(cpu.att(x,hist));x,pr2,f=cpu.hc(h1,'ffn',pr1);eid,y=cpu.moe(x);routes.append(eid);ref.append(f(y))
 with ExitStack() as st:
    ls=[st.enter_context(Lane(i)) for i in range(16)];pairs=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)];groups=[st.enter_context(Group(ls[i::2])) for i in range(2)];blk=SwaBlock(ls,pairs,groups,w,m,layer);eg=Engram(blk).apply([upload(l,h) for l in ls],tokens,0,mask=mask);err=[metrics(read(l,a,h.shape),eh) for l,a in zip(ls,eg)];out=blk.run(eg,[upload(l,pr) for l in ls],0);res=[metrics(read(l,a[0],h.shape),np.stack(ref)) for l,a in zip(ls[::2],out)];route=all(np.array_equal(read(l,b[0],(m,6),'i4'),routes) for l,b in zip(ls,blk.routed.b));print(json.dumps(dict(rows=m,dies=16,hash_exact=True,engram=err[0],residual=res[0],route_exact=route,coverage=w.coverage())),flush=True);assert max(e['rel_l2'] for e in err)<.001 and max(e['rel_l2'] for e in res)<.015 and route
if __name__=='__main__':test(sys.argv[1])

import sys,json
from contextlib import ExitStack
import numpy as np
from model.prefill_swa import SwaBlock,floats
from ops.maca import Lane
from ops.maca_collective import Group
from ops.prefill.moe_units import upload
from layer0_oracle import run

def read(l,ptr,shape,dt='f4'):
    l.select(l.device);l.sync(l.stream);a=np.empty(shape,dt);l.copy(a.ctypes.data,ptr,a.nbytes,2);return a

def metrics(a,b):
    assert np.isfinite(a).all() and a.shape==b.shape;d=a.astype('f8')-b;return dict(max_abs=float(np.abs(d).max()),rel_l2=float(np.linalg.norm(d)/max(1e-15,np.linalg.norm(b))),exact=float(np.mean(d==0)))
def test(root):
    tokens=(17,298);w,trace=run(root,tokens);m=len(tokens);emb=np.stack([floats(w.tensor('embed.weight',0,rows=(t,t+1))).ravel() for t in tokens]);h=np.tile(emb[:,None,:],(1,4,1));pre=np.tile(np.array([1,0,0,0],np.float32),(m,1));ref={k:np.stack([v[k] for v in trace]) for k in trace[0]}
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(i)) for i in range(16)];pairs=[st.enter_context(Group(lanes[i:i+2])) for i in range(0,16,2)];groups=[st.enter_context(Group(lanes[i::2])) for i in range(2)];block=SwaBlock(lanes,pairs,groups,w,m);out=block.run([upload(l,h) for l in lanes],[upload(l,pre) for l in lanes],0);report=[]
        for i,core in enumerate(block.cores):
            l=core.l;stage={};
            for key,buf in [('ax','attnx'),('ay','ay'),('mx','ffnx')]:stage[key]=metrics(read(l,core.scratch[buf],(m,5120)),ref[key]);
            stage['kv']=metrics(read(l,core.ring,(160,512))[16:16+m],ref['kv']);stage['ids_exact']=np.array_equal(read(l,block.routed.b[i][0],(m,6),'i4'),ref['ids']);
            if i%2==0:stage['residual']=metrics(read(l,out[i//2][0],(m,4,5120)),ref['residual']);stage['pre']=metrics(read(l,out[i//2][1],(m,4)),ref['pre']);
            report.append(stage)
        full=np.stack([read(l,out[i][0],(m,4,5120)) for i,l in enumerate(lanes[::2])]);inc=SwaBlock(lanes,pairs,groups,w,1);ys=[]
        for j in range(m):
            o=inc.run([upload(l,h[j:j+1]) for l in lanes],[upload(l,pre[j:j+1]) for l in lanes],j);ys.append(np.stack([read(l,o[i][0],(4,5120)) for i,l in enumerate(lanes[::2])]))
        inc_err=metrics(np.stack(ys,axis=1),full);kv_inc=max(metrics(read(core.l,core.ring,(160,512))[16:16+m],read(inc.cores[i].l,inc.cores[i].ring,(160,512))[16:16+m])['max_abs'] for i,core in enumerate(block.cores));
        used={w.index[k] for k in w.index if k.startswith('layers.0.') and ('.experts.' not in k or int(k.split('.')[4]) in set(ref['ids'].ravel()))};
        print(json.dumps(dict(dies=16,rows=m,scope='L0 SWA only, local ring (not compressed pages)',rank0=report[0],coverage=w.coverage(),used_real_shards=sorted(used&w.local),used_placeholder_shards=sorted(used-w.local),all_ids=all(v['ids_exact'] for v in report),worst_residual_rel_l2=max(v['residual']['rel_l2'] for v in report[::2]),worst_kv_rel_l2=max(v['kv']['rel_l2'] for v in report),incremental_residual=inc_err,incremental_kv_max_abs=kv_inc)),flush=True);assert kv_inc==0 and inc_err['rel_l2']<=.01
        assert all(v['ids_exact'] and v['kv']['rel_l2']<=.002 for v in report);assert all(v['residual']['rel_l2']<=.01 and v['pre']['rel_l2']<=.001 for v in report[::2]);
if __name__=='__main__':test(sys.argv[1])

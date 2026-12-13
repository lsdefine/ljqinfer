import json
from contextlib import ExitStack
import numpy as np
from model.prefill_sparse import SparseOps
from ops.maca import Lane
from ops.maca_collective import Group
from ops.prefill.moe_units import upload
from layer0_oracle import bits,bf
from maca_swa_layer import read,metrics

def main():
    rng=np.random.default_rng(348);rnd=lambda *shape:bf(rng.normal(size=shape));m=4;start=2046;n=1025;iq=rnd(m,32,128);iw=rnd(m,32);key=rnd(n,128);bank=rnd(n,512);qh=rnd(m,8,512);kv=rnd(m,512);ring=rnd(160,512);sink=rnd(8);maps=np.array([2,0],'i4');key[-1]=key[0]*8;iq[-1,0]=key[0];iw[-1,0]=64
    def physical(v):
        p=np.zeros((3072,v.shape[-1]),'u2');p[2048:]=bits(v[:1024]);p[:1]=bits(v[-1:]);return p
    ix=[];ys=[]
    for r in range(m):
        lim=(start+r+1)//2;score=np.maximum(iq[r].astype('f8')@key[:lim].T,0).T@iw[r];ids=np.argsort(-score,kind='stable')[:512];ix.append(np.sort(ids));local=[ring[16+j%144] if j<start else kv[j-start] for j in range(start+r-127,start+r+1)];rows=np.vstack([local,bank[ids]]);v=qh[r].astype('f8')@rows.T/np.sqrt(512);hi=np.maximum(v.max(1),sink);e=np.exp(v-hi[:,None]);ys.append(bf(e@rows/(e.sum(1)+np.exp(sink-hi))[:,None]));
    assert 1024 in ix[-1];op=SparseOps();refs=np.stack(ys);errs=[]
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(i)) for i in range(16)];gs=[st.enter_context(Group(lanes[i::2])) for i in range(2)];scores=[];bp=[];tab=[]
        for i,l in enumerate(lanes):
            l.select(i);r=i//2;t=upload(l,maps);tab.append(t);bp.append(upload(l,physical(bank)));sc=l.buffer(m*n*4);scores.append(sc);op.scores(upload(l,iq[:,4*r:4*r+4]),upload(l,iw[:,4*r:4*r+4]),upload(l,physical(key)),t,sc,start,2,m,n,1024,l.stream)
        for j,g in enumerate(gs):g.allreduce(scores[j::2],m*n)
        for i,l in enumerate(lanes):
            l.select(i);ids=l.buffer(m*512*4);op.ids(scores[i],ids,start,2,m,n,l.stream);got=read(l,ids,(m,512),'i4');assert np.array_equal(np.sort(got,axis=1),ix);v=l.buffer(refs.nbytes);op.joint(upload(l,qh),upload(l,kv),upload(l,ring),upload(l,sink),bp[i],tab[i],ids,v,start,2,m,n,1024,l.stream);errs.append(metrics(read(l,v,refs.shape),refs))
    worst=max(x['rel_l2'] for x in errs);assert worst<.002;print(json.dumps(dict(rows=m,start=start,candidates=n,dies=16,logical_to_physical=maps.tolist(),all_top512_sets_exact=True,last_row_reads_second_page=True,worst_rel_l2=worst,max_abs=max(x['max_abs'] for x in errs),scope='synthetic isolated ranked index and joint sparse attention')))
if __name__=='__main__':main()

"""C588 hardware gate: fixed L0 8K input, frozen partial checkpoint, exact old/new.
Run from engine root: PYTHONPATH=. python tests/test_prefill_layer_gate.py MODEL.
Wall excludes input upload, output hashing and cold allocation. Optional second argument 2 exercises the first sparse/index layer.
"""
import ctypes as C
import hashlib
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from ops.maca import Lane, P, I, checked
from ops.maca_collective import Group
from ops.prefill.moe_units import upload
from model.checkpoint_weights import Checkpoint
from model.wcache import ExpertSlabs, TextWeights
from model.maca_workspace import LayerArena
from model.prefill_swa import SwaBlock, rounded


def digest(lane, ptr, size):
    lane.select(lane.device)
    buf=np.empty(min(size,4<<20),np.uint8); h=hashlib.sha256()
    for off in range(0,size,len(buf)):
        n=min(len(buf),size-off); lane.copy(buf.ctypes.data,ptr.value+off,n,2); h.update(buf[:n])
    return h.hexdigest()


def measure(path,layer=0):
    if layer not in (0,1,2):raise ValueError(layer)
    m=8192; w=Checkpoint(path,allow_placeholders=True)
    print(json.dumps({'coverage':w.coverage()}),flush=True)
    with ExitStack() as st:
        ls=[st.enter_context(Lane(i)) for i in range(16)]
        ps=[st.enter_context(Group(ls[i:i+2])) for i in range(0,16,2)]
        gs=[st.enter_context(Group(ls[i::2])) for i in range(2)]
        if layer==1:TextWeights(ls,w,layers=(1,))
        else:w.expert_slabs=ExpertSlabs(ls,w,[layer])
        arena=LayerArena(ls)
        if layer==2:
            from model.maca_paging import PageTable
            from model.maca_source import Source
            from model.prefill_sparse import SparseBlock
            table=PageTable(ls,1,m,4); source=Source(table,w,layer,m,arena)
            block=SparseBlock(ls,ps,gs,w,m,layer,source,arena=arena)
        else:block=SwaBlock(ls,ps,gs,w,m,layer,arena)
        fast=block.routed.fast
        rng=np.random.default_rng(588); host=rounded(rng.standard_normal((m,4,5120),dtype=np.float32)); h=[upload(l,host) for l in ls];del host
        pre=np.zeros((m,4),'f4');pre[:,0]=1; p=[upload(l,pre) for l in ls]
        lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/libljq_slots.so'))
        oldup=checked(lib,'slots_up',*([P]*8),I,P);olddown=checked(lib,'slots_down',*([P]*7),I,P)
        candidate=(fast.up,fast.down)
        def sync():
            for l in ls:l.select(l.device);l.sync(l.stream)
        from model.prefill_engram import Engram
        eg=Engram(block);tokens=rng.integers(0,129280,m).tolist()
        def once():
            if layer==2:source.pos.fill(0)
            block.position=0;sync(); t=time.perf_counter();o=block.run(eg.apply(h,tokens,0) if layer==1 else h,p,0);sync();return o,(time.perf_counter()-t)*1000
        ids_by_stream={l.stream.value:b[0] for l,b in zip(ls,block.routed.b)}
        def profile(stage):
            # Disjoint launch intervals on die 0 only; includes stream waits. No claim of all-die occupancy.
            lane=ls[0]; spans=[]; core=block.cores[0]; key=['attention_mm']
            def event():
                lane.select(0); e=P();checked(lane.r,'mcEventCreate',C.POINTER(P))(C.byref(e));checked(lane.r,'mcEventRecord',P,P)(e,lane.stream);return e
            undo=[]
            def wrap(owner,attr,label,select_stream=False):
                old=getattr(owner,attr)
                undo.append((owner,attr,old))
                def call(*args,**kw):
                    if select_stream and args[-1]!=lane.stream:return old(*args,**kw)
                    a=event();v=old(*args,**kw);b=event();spans.append((label() if callable(label) else label,a,b));return v
                setattr(owner,attr,call)
            linear=core.linear
            def classified(name,*a,**kw):
                key[0]='indexer_mm' if 'indexer' in name else 'engram_mm' if 'engram.' in name else 'shared_mm' if 'shared_experts' in name else 'hc_mm' if name.startswith('hc_') else 'router_mm' if 'ffn.gate' in name else 'attention_mm'
                return linear(name,*a,**kw)
            undo.append((core,"linear",linear));core.linear=classified;wrap(core,'mm',lambda:key[0]);wrap(core,'attend','swa');wrap(fast,'up','routed_w13',True);wrap(fast,'down','routed_w2',True);wrap(fast,'emit','routed_combine',True);wrap(ps[0],'allreduce','pair_mccl');wrap(gs[0],'allreduce','tp_mccl')
            for n in ('round','rms','hc','finish','qdq','act','pack','add','rot'):wrap(core,n,'pointwise')
            if layer==2:
                for n,label in [('scores','indexer'),('ids','indexer'),('query4','indexer'),('joint','sparse_attention')]:wrap(block.op,n,label,True)
                wrap(source.c[0][0],'mm','source_mm')
            if layer==1:wrap(eg,'apply','engram_inclusive') # overlaps TP, pair and MM spans
            _,wall=once();times={};lane.select(0)
            for label,a,b in spans:
                ms=C.c_float();checked(lane.r,'mcEventElapsedTime',C.POINTER(C.c_float),P,P)(C.byref(ms),a,b);times[label]=times.get(label,0)+ms.value
                for e in (a,b):checked(lane.r,'mcEventDestroy',P)(e)
            print(json.dumps({'profile':stage,'profiled_wall_ms':wall,'die0_stream_ms':times}),flush=True)
            for obj,attr,fn in reversed(undo):setattr(obj,attr,fn)
        if __import__('os').environ.get('ROUND2_REFERENCE'):
            from importlib.util import spec_from_file_location,module_from_spec
            spec=spec_from_file_location('frozen_engram',__import__('os').environ['ENGRAM_REFERENCE']);mod=module_from_spec(spec);spec.loader.exec_module(mod)
            candidate_eg=eg.apply; frozen_eg=mod.Engram(block).apply
            ref_lib=C.CDLL(__import__('os').environ['ROUND2_REFERENCE']); attrs=[]
            mm_owners=list(block.cores)+(list(v[0] for v in source.c) if layer==2 else [])
            for c in mm_owners:attrs.append((c,'mm',c.mm,checked(ref_lib,'swa_mm',P,P,P,P,I,I,I)))
            for c in block.cores:
                for n,sig in [('hc','ppppppip'),('finish','pppppip')]:attrs.append((c,n,getattr(c,n),checked(ref_lib,'swa_'+n,*[I if k=='i' else P for k in sig])))
            if layer==2:attrs.append((block.op,'joint',block.op.joint,checked(ref_lib,'sparse_joint',*[P]*8,*[I]*5,P)))
            fast=block.routed.fast;refslots=C.CDLL(__import__('os').environ['SLOTS_REFERENCE']);attrs.append((fast,'up',fast.up,checked(refslots,'grouped_up',*([P]*11),I,P)))
            def readout(l,v,count):
                l.select(l.device); z=np.empty(count,'f4');l.copy(z.ctypes.data,v,z.nbytes,2);return z
            def read_ids(l,v,cols):return readout(l,v,m*cols).view('i4').reshape(m,cols)
            def routes():return [read_ids(l,b[0],6) for l,b in zip(ls,block.routed.b)]
            def cosrel(a,b):
                aa=bb=ab=dd=0.
                for at in range(0,len(b),1<<20):
                    x=a[at:at+(1<<20)].astype('f8');y=b[at:at+(1<<20)].astype('f8');e=x-y
                    aa+=x@x;bb+=y@y;ab+=x@y;dd+=e@e
                return [float(ab/(aa*bb)**.5) if aa and bb else float(aa==bb),float((dd/max(bb,1e-30))**.5)]
            def core_snapshot(fp32):
                # Separate untimed run; capture the accumulator output BEFORE inverse RoPE.
                targets=[(block.op,'joint')] if layer==2 else [(c,'attend') for c in block.cores];values=[];save=[]
                for owner,name in targets:
                    normal=getattr(owner,name);save.append((owner,name,normal))
                    func=(checked(truth,'sparse_joint',*[P]*8,*[I]*5,P) if layer==2 else checked(truth,'swa_attend',*[P]*5,I,I,P)) if fp32 else normal
                    def grab(*args,func=func):
                        func(*args);l=ls[len(values)];l.sync(l.stream);values.append(readout(l,args[7 if layer==2 else 4],m*4096))
                    setattr(owner,name,grab)
                try:once()
                finally:
                    for owner,name,normal in save:setattr(owner,name,normal)
                return values
            import os
            truth=C.CDLL(os.environ['ATTN_FP32_REFERENCE']);ref=[]
            eg.apply=frozen_eg
            for owner,attr,_,fn in attrs:setattr(owner,attr,fn)
            once();samples=[]
            for _ in range(3):o,ms=once();samples.append(ms)
            for l,out in zip(ls[::2],o):ref.append([readout(l,v,m*n) for v,n in zip(out,(20480,4))]);
            route_ref=routes();id_ref=read_ids(ls[0],block.last[3][0],512) if layer==2 else None
            profile("reference")
            print(json.dumps({'layer':layer,'reference_ms':samples}),flush=True)
            if layer==1:
                y=frozen_eg(h,tokens,0);sync();engref=[readout(l,ptr,m*20480) for l,ptr in zip(ls,y)]
                for owner,attr,fn,_ in attrs:setattr(owner,attr,fn)
                y=candidate_eg(h,tokens,0);sync();em=[cosrel(readout(l,ptr,m*20480),ref) for l,ptr,ref in zip(ls,y,engref)];del engref
                print(json.dumps({'engram_min_cosine':min(x[0] for x in em),'engram_max_rel_l2':max(x[1] for x in em)}),flush=True);assert min(x[0] for x in em)>=.9999 and max(x[1] for x in em)<=.002
            eg.apply=candidate_eg
            for owner,attr,fn,_ in attrs:setattr(owner,attr,fn)
            once();samples=[];hashes=[];metrics=[]
            for rep in range(3):
                o,ms=once();samples.append(ms);hs=[]
                for l,out,reference in zip(ls[::2],o,ref):
                    for v,n,b0 in zip(out,(20480,4),reference):
                        a0=readout(l,v,m*n);hs.append(hashlib.sha256(a0).hexdigest())
                        if rep==0:
                            metrics.append(cosrel(a0,b0))
                hashes.append(hs)
            result={'layer':layer,'candidate_ms':samples,'min_cosine':min(x[0] for x in metrics),'max_rel_l2':max(x[1] for x in metrics),'exact_replay':hashes[0]==hashes[1]==hashes[2]}
            rr=routes();match=np.stack([(x[:,:,None]==y[:,None,:]).any(axis=2) for x,y in zip(rr,route_ref)]);result.update(expert_set_fraction=float(match.mean()),tokens_all6_fraction=float(match.all(axis=2).mean()))
            if layer==2:
                cur=read_ids(ls[0],block.last[3][0],512);valid=cur>=0
                assert np.all((cur[:,1:]>cur[:,:-1])|~valid[:,1:])
                result['top512_exact_rows']=float(np.all(np.sort(cur,axis=1)==np.sort(id_ref,axis=1),axis=1).mean());result['top512_overlap']=sum(len(np.intersect1d(x[x>=0],y[y>=0])) for x,y in zip(cur,id_ref))/int(valid.sum())
            core_ref=core_snapshot(True) # Same candidate Q/K/V, isolate attention kernel error.
            cm=[cosrel(a,b) for a,b in zip(core_snapshot(False),core_ref)];assert len(cm)==16
            result.update(attn_out_min_cosine=min(x[0] for x in cm),attn_out_max_rel_l2=max(x[1] for x in cm));print(json.dumps(result),flush=True)
            assert result['min_cosine']>=.998 and result['exact_replay'] and result.get('top512_overlap',1)>=.999
            assert result['attn_out_min_cosine']>=.9999 and result['attn_out_max_rel_l2']<=.002
        else:
            ref=None
            for name,funcs in [('old',(lambda s,i,b,c,o,*a:oldup(s,i,*a),lambda s,b,c,o,*a:olddown(s,ids_by_stream[a[-1].value],*a))),('mma',candidate)]:
                fast.up,fast.down=funcs;once();result=[]
                for _ in range(3):
                    o,ms=once();result.append(ms)
                hashes=[[digest(l,v,m*n*4) for v,n in zip(out,(20480,4))] for l,out in zip(ls[::2],o)]
                print(json.dumps({'layer':layer,'implementation':name,'rows':m,'wall_ms':result,'rank_digests':hashes,'exact_vs_reference':hashes==ref if ref else None}),flush=True)
                if ref is None:ref=hashes
                else:assert hashes==ref,'changed residual or HC pre'

        profile("candidate")

if __name__=='__main__':measure(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)

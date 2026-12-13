import json,sys,math
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import layer0_oracle as cpu
from maca_source_pages import encode
from maca_swa_layer import read,metrics
from model.maca_source import Source
from model.prefill_sparse import SparseBlock
from model.maca_paging import PageTable
from model.checkpoint_weights import Checkpoint
from ops.maca import Lane
from ops.maca_collective import Group
from ops.prefill.moe_units import upload

def oracle(w,h,p,layer,bank):
    cpu.ck=w;cpu.L=f'layers.{layer}.';cpu.A=cpu.L+'attn.';cpu.w.cache_clear();cpu.unpack.cache_clear();xs=[];hist=[];out=[];nxt=[];ids=[];ays=[]
    cfg=json.loads((Path(__file__).resolve().parents[1]/'model/v41_config.json').read_text());theta=cfg['compress_rope_theta'];f=theta**(-np.arange(32)/32);corr=lambda b:32*math.log(cfg['original_seq_len']/(b*2*np.pi))/math.log(theta);u=np.clip((np.arange(32)-math.floor(corr(32)))/(math.ceil(corr(1))-math.floor(corr(32))),0,1);f*=1-u+u/cfg['rope_factor'];key=lambda n:cpu.w(cpu.A+'compressor.'+n+'.weight');bf=cpu.bf
    def rot(a,i):
        b=a.copy();z=(a[...,-64::2]+1j*a[...,-63::2])*np.exp(1j*i*f);b[...,-64::2]=bf(z.real);b[...,-63::2]=bf(z.imag);return b
    for i,(hh,pp) in enumerate(zip(h,p)):
        x,pr,finish=cpu.hc(hh,'attn',pp);xs.append(x)
        if layer==2 and i%2:
            v=np.stack(xs[-2:])@key('wkv').T;s=np.stack(xs[-2:])@key('wgate').T;e=np.exp(s-s.max(0));raw=cpu.rms(bf((e*v/e.sum(0)).sum(0)),key('norm'));bank.append(encode(raw[None],np.array([i-1]),512,f)[0]);
        ay=cpu.att(x,hist,rot=rot,source=bank[:(i+1)//2]);ays.append(ay);yy=finish(ay);xx,pp,fin=cpu.hc(yy,'ffn',pr);eid,my=cpu.moe(xx);ids.append(eid);out.append(fin(my));nxt.append(pp)
    return np.stack(out),np.stack(nxt),np.stack(ids),np.stack(hist),np.stack(ays)

def test(root):
    w=Checkpoint(root,allow_placeholders=True);m=4;rng=np.random.default_rng(1807);h=cpu.bf(rng.normal(0,1,(m,4,5120)));pre=np.full((m,4),.25,'f4');bank=[];results=[]
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(i)) for i in range(16)];pairs=[st.enter_context(Group(lanes[i:i+2])) for i in range(0,16,2)];groups=[st.enter_context(Group(lanes[i::2])) for i in range(2)];tab=PageTable(lanes,2,4096,4);tab.ensure(0,1);src=Source(tab,w,2,m);sel=None
        for layer in (2,3):
            ref,np_,ids,kv,ay=oracle(w,h,pre,layer,bank);blk=SparseBlock(lanes,pairs,groups,w,m,layer,src,1);out=blk.run([upload(l,h) for l in lanes],[upload(l,pre) for l in lanes],0,selection=sel);sel=src.selection
            res=[metrics(read(l,v[0],ref.shape),ref) for l,v in zip(lanes[::2],out)];gates=[metrics(read(l,v[1],np_.shape),np_) for l,v in zip(lanes[::2],out)];local=[metrics(read(a.l,a.ring,(160,512))[16:16+m],kv) for a in blk.cores];exact=all(np.array_equal(read(a.l,b[0],ids.shape,'i4'),ids) for a,b in zip(blk.cores,blk.routed.b));page=int(tab.host[1,0]);source_err=max(metrics((read(l,d.value+page*1024*1024,(2,512),'u2').astype('u4')<<16).view('f4'),np.stack(bank))['rel_l2'] for l,d in zip(lanes,src.kv.pool));results.append(dict(layer=layer,residual=res[0],pre=gates[0],window=local[0],route_exact=exact,source_rel=source_err,attention=metrics(read(lanes[0],blk.cores[0].scratch['ay'],ay.shape),ay)));print('layer',results[-1],flush=True);assert exact and max(e['rel_l2'] for e in res)<.015 and max(e['rel_l2'] for e in gates)<.002 and source_err<.01
            # Identical next-layer inputs; each block comparison isolates its own error.
            h=read(lanes[0],out[0][0],ref.shape);pre=read(lanes[0],out[0][1],np_.shape)
        print(json.dumps(dict(coverage=w.coverage(),rows=m,dies=16,physical_source_page=int(tab.host[1,0]),layers=results)))
if __name__=='__main__':test(sys.argv[1])

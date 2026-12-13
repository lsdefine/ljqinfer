import json,sys
from contextlib import ExitStack
import numpy as np
from model.maca_source import Source
from model.maca_paging import PageTable
from model.checkpoint_weights import Checkpoint
from model.prefill_swa import rounded as bf,floats
from ops.maca import Lane
from ops.prefill.moe_units import upload
from maca_swa_layer import read,metrics

def encode(x,pos,d,f):
    x=x.copy();v=x[:,-64:].astype('f8');ang=pos[:,None]*f;re=v[:,::2]*np.cos(ang)-v[:,1::2]*np.sin(ang);im=v[:,::2]*np.sin(ang)+v[:,1::2]*np.cos(ang);x[:,-64::2]=bf(re.astype('f4'));x[:,-63::2]=bf(im.astype('f4'));w=16 if d==512 else 32;y=x.reshape(len(x),-1,w);hi=abs(y).max(2,keepdims=True);s=np.maximum(hi,6/512)/6 if w==16 else 2**np.ceil(np.log2(np.maximum(hi,6*np.finfo('f4').tiny)/6));
    if w==16:
        delta=2**np.maximum(-9,np.floor(np.log2(s))-3);s=np.minimum(448,np.rint(s/delta)*delta)
    vals=np.array([0,.5,1,1.5,2,3,4,6],dtype='f4');v=np.abs(y/s);code=np.zeros_like(v,dtype=np.int32)
    for j,edge in enumerate((vals[1:]+vals[:-1])/2):code+=(v>=edge) if j%2 else (v>edge)
    return bf((np.sign(y)*vals[code]*s).reshape(-1,d))

def test(root):
    w=Checkpoint(root,allow_placeholders=True);rng=np.random.default_rng(10181);m=2050;h=bf(rng.standard_normal((m,5120),dtype=np.float32));j=np.array([0,1,1022,1023,1024]);p=2*j;hh=h[np.stack([p,p+1],1).ravel()];key=lambda k:floats(w.tensor('layers.2.attn.'+k+'.weight',0));v=(hh@key('compressor.wkv').T).reshape(-1,2,512);s=(hh@key('compressor.wgate').T).reshape(-1,2,512);s=np.exp(s-s.max(1,keepdims=True));raw=bf((v*s/s.sum(1,keepdims=True)).sum(1));norm=lambda x,k:bf(x*(np.mean(x*x,1,keepdims=True)+1e-20)**-.5*key(k));raw=norm(raw,'compressor.norm');ix=norm(bf(raw@key('indexer.wk').T),'indexer.k_norm');cfg=json.loads((__import__('pathlib').Path(__file__).resolve().parents[1]/'model/v41_config.json').read_text());import math
    f=cfg['compress_rope_theta']**(-np.arange(32)/32);corr=lambda rot:32*math.log(cfg['original_seq_len']/(2*np.pi*rot))/math.log(cfg['compress_rope_theta']);lo=math.floor(corr(cfg['beta_fast']));hi=math.ceil(corr(cfg['beta_slow']));r=np.clip((np.arange(32)-lo)/(hi-lo),0,1);f=f*(1-r+r/cfg['rope_factor']);refs=[encode(x,p,d,f) for x,d in [(raw,512),(ix,128)]];errs=[]
    with ExitStack() as st:
        lanes=[st.enter_context(Lane(i)) for i in range(16)];t=PageTable(lanes,2,4096,3);src=Source(t,w,2,2047);t.ensure(0,2048);t.ensure(1,2048);off=0
        for count in [2047,1,2]:
            x=[upload(l,h[off:off+count]) for l in lanes];src.append(0,x,count);off+=count
        assert list(t.host[0])==[0,2];ids=t.host[0,j//1024]*1024+j%1024
        for i,l in enumerate(lanes):
            for pool,d,ref in zip([src.kv,src.idx],[512,128],refs):
                b=read(l,pool.pool[i],(3072,d),'u2');y=floats(b[ids]);errs.append(metrics(y,ref));assert errs[-1]['rel_l2']<.04
            assert read(l,src.c[i][-1],(1,),'i4')[0]==0
    print(json.dumps(dict(rows=m,sampled=j.tolist(),dies=16,physical_pages=[0,2],kv=errs[0],index=errs[1],max_relative=max(e['rel_l2'] for e in errs),coverage=w.coverage(),scope='L2 source append only')))
if __name__=='__main__':test(sys.argv[1])

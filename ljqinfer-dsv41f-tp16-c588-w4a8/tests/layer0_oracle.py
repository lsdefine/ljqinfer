"""Independent host oracle, only released layer 0 (SWA, no Engram or source pool)."""
import hashlib,json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from model.weights import placement
from model.checkpoint_weights import Checkpoint
def bits(x):
 u=np.asarray(x,dtype='f4').view('u4');return ((u+32767+((u>>16)&1))>>16).astype('u2')
def bf(x):return (bits(x).astype('u4')<<16).view('f4')
@lru_cache(64)
def w(k):
 role=placement(k);x=np.concatenate([ck.tensor(k,i) for i in range(8)],axis=role.axis) if role.kind=='tp' else ck.tensor(k,0)
 return (x.astype('u4')<<16).view('f4') if ck.spec[k][0]=='BF16' else x
L='layers.0.';A=L+'attn.'
def rms(x,n):return bf(x*(np.mean(x.astype('f8')**2)+1e-20)**-.5*n)
def hc(h,k,pre):
 pref=L+'hc_'+k+'_';z=w(pref+'fn')@h.flatten()/(np.mean(h.astype('f8')**2)+1e-20)**.5;b=w(pref+'base');s=w(pref+'scale');sig=lambda v:1/(1+np.exp(-v));nxt=sig(z[:4]*s[0]+b[:4])+1e-6;post=2*sig(z[4:8]*s[1]+b[4:8]);v=(z[8:]*s[2]+b[8:]).reshape(4,4);v=np.exp(v-v.max(1,keepdims=True));v=v/v.sum(1,keepdims=True)+1e-6
 for i in range(20):
  if i:v/=v.sum(1,keepdims=True)+1e-6
  v/=v.sum(0,keepdims=True)+1e-6
 return rms(bf(pre@h),w(L+k+'_norm.weight')),nxt,lambda y:bf(post[:,None]*y+v.T@h)
def rotate(x,pos):
 y=x.copy();z=x[...,-64::2]+1j*x[...,-63::2];v=z*np.exp(1j*pos*10000.**(-np.arange(32)/32));y[...,-64::2]=bf(v.real);y[...,-63::2]=bf(v.imag);return y
def att(x,hist,*,rot=rotate,source=()):
 pos=len(hist);qr=rms(bf(w(A+'wq_a.weight')@x),w(A+'q_norm.weight'));kv=rot(rms(bf(w(A+'wkv.weight')@x),w(A+'kv_norm.weight')),pos).reshape(-1,32);s=2.**np.ceil(np.log2(np.maximum(np.abs(kv).max(1,keepdims=True),1e-4)/448));u=np.clip(kv/s,-448,448);delta=2.**np.maximum(-9,np.floor(np.log2(np.maximum(abs(u),1e-30)))-3);hist.append(bf(np.rint(u/delta)*delta*s).ravel());bank=np.asarray([*hist[-128:],*source]);sink=w(A+'attn_sink');vals=[]
 for r in range(8):
  q=bf(w(A+'wq_b.weight')[4096*r:4096*(r+1)]*w(A+'wq_b.weight_scale')[4096*r:4096*(r+1)]);q=rot(bf(q@qr).reshape(8,512),pos);z=q.astype('f8')@bank.T/np.sqrt(512);ss=sink[8*r:8*r+8];m=np.maximum(z.max(1),ss);e=np.exp(z-m[:,None]);y=bf(e@bank/(e.sum(1)+np.exp(ss-m))[:,None]);v=rot(y,-pos).ravel();o=bf(w(A+'wo_a.weight')[1024*r:1024*r+1024]@v);vals.append(bf(w(A+'wo_b.weight')[:,1024*r:1024*r+1024]@o))
 return bf(np.sum(vals,axis=0))
def quant(x):
 s=max(abs(x))/127;return (np.rint(x/s).astype('i4') if s else np.zeros_like(x,dtype='i4')),s
@lru_cache(6)
def unpack(k):
 a=w(k+'weight').view('u1');b=np.empty((2*len(a),a.shape[1]),'i1');b[::2]=(a<<4).view('i1')>>4;b[1::2]=a.view('i1')>>4;return b

def moe(x):
 g=L+'ffn.gate.';sc=np.sqrt(np.logaddexp(0,w(g+'weight').astype('f8')@x));ids=np.argsort(-(sc+w(g+'bias')),kind='stable')[:6];prob=sc[ids]*1.5/sc[ids].sum();out=0
 for expert,p in zip([*ids,384],[*prob,1.]):
  shared=expert==384;pre=L+'ffn.'+('shared_experts' if shared else 'experts.'+str(expert))+'.';
  def linear(j,x,cols):
   k=pre+f'w{j}.';scale=w(k+'weight_scale');
   if shared:return bf(bf(w(k+'weight')[:,cols]*scale)@x)
   q,s=quant(x);z=unpack(k)[:,cols].astype('i4')@q;return bf((z*scale[:,0]*s).astype('f2'))
  u=linear(1,x,slice(None)).clip(max=10);v=linear(3,x,slice(None)).clip(-10,10);act=bf(u*np.exp(-np.logaddexp(0,-u))*v*p);out+=sum(linear(2,act[i:i+288],slice(i,i+288)) for i in range(0,2304,288))
 return ids.astype('i4'),bf(out)
def step(embedding,hist):
 h=np.tile(embedding,(4,1));ax,pre,finish=hc(h,'attn',np.array([1,0,0,0]));ay=att(ax,hist);h=finish(ay);mx,nxt,finish=hc(h,'ffn',pre);ids,my=moe(mx);residual=finish(my);return dict(ax=ax,ay=ay,mx=mx,my=my,ids=ids,residual=residual,pre=nxt)

def run(root,tokens=(17,298)):
 global ck
 ck=Checkpoint(root,allow_placeholders=True);w.cache_clear();unpack.cache_clear();hist=[];trace=[]
 for tok in tokens:
  e=ck.tensor('embed.weight',0,rows=(tok,tok+1));a=step((e.astype('u4')<<16).view('f4').ravel(),hist);a['kv']=hist[-1];trace.append(a)
  for v in a.values():assert np.isfinite(v).all()
 return ck,trace
if __name__=='__main__':
 ck,trace=run(sys.argv[1]);print(json.dumps(dict(coverage=ck.coverage(),rows=[dict(ids=t['ids'].tolist(),residual_norm=float(np.linalg.norm(t['residual'])),kv_norm=float(np.linalg.norm(t['kv'])),digests={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in t.items()}) for t in trace])))

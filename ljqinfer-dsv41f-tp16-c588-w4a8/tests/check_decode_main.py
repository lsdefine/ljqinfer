from decode_oracle import *
def cpu(x):return x.cpu().double()
def f(*shape):return torch.randn(shape).cuda().contiguous()
def out(shape,dtype):return torch.empty(shape,dtype=dtype,device='cuda').contiguous()
F=torch.float32;L=torch.int64;H=torch.float16;eps=1e-6
x=rand(6,4,5120);pre=f(6,4);w=f(5120);y=out((6,5120),B);run('dec_hc_norm',x,pre,w,y,1,eps);z=(cpu(x)*cpu(pre)[:,:,None]).sum(1).bfloat16().double();ck('hc norm',y,(z*torch.rsqrt(z.square().mean(1,True)+eps)*cpu(w)).bfloat16(),.04)
z=f(6,24);st=f(6,1);sc=f(3);base=f(24);a=cpu(z)*cpu(st);pp=out((6,4),F);po=torch.empty_like(pp);co=out((6,4,4),F);run('dec_hc_scale_gates',z,st,sc,base,pp,po,co,1,5,eps);ck('scaled z',z,a,1e-6);ck('pre',pp,(a[:,:4]*cpu(sc)[0]+cpu(base)[:4]).sigmoid()+eps,1e-6);ck('post',po,2*(a[:,4:8]*cpu(sc)[1]+cpu(base)[4:8]).sigmoid(),1e-6);z=(a[:,8:]*cpu(sc)[2]+cpu(base)[8:]).reshape(6,4,4).softmax(2)+eps
for i in range(5):
    if i:z=z/(z.sum(2,True)+eps)
    z=z/(z.sum(1,True)+eps)
ck('comb',co,z,1e-6)
i=torch.tensor([[2,3,4,5,6,7]]*4,device='cuda');g=i+1;g[1,1]=11;i[2,2]=-1;m=torch.tensor([[0,18,1,0,0,0,0,0],[1,20,1,0,0,0,0,0],[2,2,1,0,0,0,0,0],[4,3,0,0,0,0,0,0]],device='cuda');r=torch.empty_like(m);run('dec_accept',i,g,m,r,4,3);expected=m.cpu().clone();expected[:,2:6]=torch.tensor([[6,8,1,0],[2,11,1,0],[0,-1,1,2],[0,-1,0,0]]);ck('accept',r,expected)
logit=f(6,384);bias=f(384)*.05;id=out((6,6),L);prob=out((6,6),F);run('dec_route',logit,bias,id,prob,1,.82,2.1);score=torch.nn.functional.softplus(cpu(logit)/.82).sqrt();ix=(score+cpu(bias)).argsort(1,descending=True)[:,:6];p=score.gather(1,ix);ck('ids',id,ix);ck('probability',prob,2.1*p/p.sum(1,True),5e-7)
x=rand(6,5120);yr=out((36,5120),B);sp=out((36,),F);inv=out((36,),L);ends=out((384,),L);run('dec_dispatch',x,id,prob,yr,sp,inv,ends,1);order=ix.flatten().argsort(stable=True);ck('dispatch rows',yr,x.cpu()[order//6]);ck('sorted prob',sp,prob.cpu().flatten()[order]);ck('inverse',inv,order.argsort());ck('prefix',ends,ix.flatten().bincount(minlength=384).cumsum(0))
h=f(36,576).half();gate,u=cpu(h).bfloat16().double().chunk(2,1);gate=gate.clamp_max(10);ref=(gate*gate.sigmoid()*u.clamp(-10,10)*cpu(sp)[:,None]).bfloat16()
for n,sym in [(288,'dec_routed_act'),(320,'dec_routed_act_padded')]:
    y=out((36,n),B);run(sym,h,sp,y,1);ck(sym,y,torch.nn.functional.pad(ref,(0,n-288)),.008)
h=f(36,5120).half();y=out((6,5120),F);run('dec_routed_combine',h,inv,y,1);ck('combine',y,cpu(h).bfloat16().double()[inv.cpu()].reshape(6,6,5120).sum(1),1e-6)
i=torch.randint(-127,127,(18,256),device='cuda',dtype=torch.int8);s=f(18,8);y=out((18,256),B);run('dec_engram_rows_i8',i,s,y,1);ck('engram rows',y,(cpu(i)*cpu(s).repeat_interleave(32,1)).bfloat16())
x=rand(6,4,5120);a=f(6,4,5120);kv=f(6,5,5120);w=f(4,5120);y=torch.empty_like(x);run('dec_engram_gate',x,a,kv,w,y,1,eps);a=cpu(a);k=cpu(kv).bfloat16().double();dot=(a*k[:,:4]*cpu(w)).sum(2,True)*torch.rsqrt(a.square().mean(2,True)+eps)*torch.rsqrt(k[:,:4].square().mean(2,True)+eps)/5120**.5;gate=(dot.abs().clamp_min(1e-6).sqrt().copysign(dot)).sigmoid();ck('engram gate',y,(cpu(x)+gate*k[:,4:]).bfloat16(),.016)

x=rand(6,4,5120); y=torch.zeros((6,3,5120),dtype=B,device='cuda').contiguous();run('dec_ds_features',x,y,1,2);ck('features',y[:,2],x.cpu().float().mean(1).bfloat16());ck('features guards',y[:,:2],torch.zeros_like(y[:,:2]).cpu())

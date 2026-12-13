from decode_oracle import *
def dev(x):return x.cuda().contiguous()
def emp(*shape,dtype=torch.float32):return torch.empty(shape,device='cuda',dtype=dtype)
b=4;r=torch.tensor([[0,148,3,92,1,0,0,0],[1,3,1,34,1,0,0,0],[1,8,4,99,1,0,0,0],[3,6,5,88,1,1,0,0]]);dr=dev(r);inv=torch.arange(32).float()/64;sf,df=emp(b,6,64),emp(b,6,64);pre=emp(b,6,4);ids=emp(b,6,dtype=torch.long);run('dec_ds_prepare',dr,dev(inv),sf,df,pre,ids,b,b)
for k,y in enumerate([sf,df]):
    pos=torch.zeros(b,6);pos[0]=149+torch.arange(6)+3*k;a=pos.double()[:,:,None]*inv.double();ck('phase '+str(k),y,torch.stack([a.cos(),a.sin()],-1).flatten(2),1e-6)
t=torch.zeros(b,6,4);t[0,:5,0]=1;ck('PRE',pre,t);want=torch.full((b,6),-1);want[0]=torch.tensor([92]+[128799]*5);ck('ids',ids,want)
k=rand(b,6,512);h=rand(b,160,512);ref=h.cpu();run('dec_ds_seed',k,dr,h,b,b,144,16);ref[0,21:24]=k.cpu()[0,:3];ck('seed and guards',h,ref)
w=rand(16160,256);out=emp(b,256,dtype=B);run('dec_ds_lookup',ids,w,out,b,0,0,1);ref=torch.zeros(b,256,dtype=B);ref[0]=w.cpu()[92];ck('lookup',out,ref)
g=dev(torch.arange(b*6).view(b,6));run('dec_ds_chain',g,ids,dr,b,2,b);want[0,3]=2;ck('chain',ids,want)
l=rand(b,6,16160).float().contiguous();m=rand(b,16160).float();o=emp(b,6,16160);o.zero_();run('dec_ds_bias',l,m,o,b,3);ref=torch.zeros_like(o.cpu());ref[:,3]=l.cpu()[:,3]+m.cpu();ck('bias and guards',o,ref)
h=rand(6,4,5120);flat=emp(6,20480);s=emp(6);run('dec_hc_prepare',h,flat,s,1,1e-6);ref=h.cpu().double().view(6,-1);ck('flat',flat,ref);ck('stats',s,(ref.square().mean(1)+1e-6).rsqrt(),1e-6)
x=rand(6,5120);p=dev(torch.randint(-3,4,(6,4)).float());c=dev(torch.randint(-2,3,(6,4,4)).float());y=torch.empty_like(h);run('dec_hc_expand',x,h,p,c,y,1);ref=torch.einsum('rsk,rsg->rgk',h.cpu().double(),c.cpu().double())+p.cpu()[:,:,None]*x.cpu()[:,None,:].double();ck('expand',y,ref.bfloat16())

l=dev(torch.randn(6,128));bias=dev(torch.randn(128));id=emp(6,3,dtype=torch.long);pr=emp(6,3);run('dec_ds_route',l,bias,id,pr,1,1.2,.7);score=torch.nn.functional.softplus(l.cpu().double()/1.2).sqrt();ii=(score+bias.cpu()).topk(3).indices;pp=score.gather(1,ii);ck('draft ids',id,ii);ck('draft p',pr,pp/pp.sum(1,keepdim=True)*.7,1e-6)
x=rand(6,5120);y=emp(18,5120,dtype=B);sp=emp(18);iv=emp(18,dtype=torch.long);en=emp(128,dtype=torch.long);run('dec_ds_dispatch',x,id,pr,y,sp,iv,en,1);order=ii.flatten().argsort(stable=True);ck('dispatch',y,x.cpu()[order//3]);ck('ends',en,ii.flatten().bincount(minlength=128).cumsum(0));ck('sp',sp,pr.cpu().flatten()[order]);ck('iv',iv,order.argsort());z=emp(6,5120);run('dec_ds_combine',y,iv,z,1);ck('combine',z,x.cpu().double()*3)
h=rand(18,576);y=emp(18,288,dtype=B);run('dec_ds_routed_act',h,sp,y,1);g,u=h.cpu().double().chunk(2,1);ck('act',y,(torch.nn.functional.silu(g.clamp_max(10))*u.clamp(-10,10)*sp.cpu()[:,None]).bfloat16(),.002)
x=rand(6,512);ref=x.cpu();a=ref[:,:448].double().reshape(-1,32);scale=(a.abs().amax(1,keepdim=True).clamp_min(1e-4)/448).log2().ceil().exp2();u=a.abs()/scale;step=(u.log2().floor().clamp_min(-6)-3).exp2();ref[:,:448]=((u/step).round().mul(step).clamp_max(448)*scale*a.sign()).view(6,448).bfloat16();run('dec_ds_kv_fp8',x,1);ck('fp8',x,ref)
q=rand(b,6,8,512);kv=rand(b,6,512);history=rand(b,160,512);si=dev(torch.randn(8));y=torch.empty_like(q);run('dec_ds_attention',q,kv,history,dr,si,y,b,b,144,16);ref=torch.zeros_like(y.cpu());keys=torch.cat((history.cpu()[0,16+torch.arange(24,152)%144],kv.cpu()[0,:5])).double();logits=q.cpu()[0,:5].double()@keys.T/(512**.5);ref[0,:5]=(torch.cat((logits,si.cpu()[None,:,None].expand(5,8,1)),-1).softmax(-1)[:,:,:-1]@keys).bfloat16();ck('draft attention',y,ref,.002)

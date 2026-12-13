from decode_oracle import *
sl=torch.tensor([1,0]).cuda();st=torch.tensor([131,2]).cuda();ac=torch.tensor([1,0]).cuda();q=rand(2,6,2,512);r=rand(2,132,512);n=rand(2,6,512);sink=torch.tensor([-2.,3.]).cuda();y=torch.empty_like(q);bank=rand(4,32,512);cp=rand(2,6,512);pt=torch.tensor([[0,1,2],[2,-1,0]]).cuda();ids=torch.full((2,6,512),-1,device='cuda');ids[:,:,:7]=torch.tensor([0,32,64,65,66,67,88],device='cuda');
for rat in (0,1,2):
    args=(q,r,n,sl,st,ac,sink,y);run('dec_csa_q6',*args,bank,pt,cp,ids,2,2,2,128,4,4,3,32,rat) if rat else run('dec_swa_q6',*args,2,2,2,128,4)
    ref=torch.zeros_like(q,device='cpu');rr,nn,bb,cc,qq=[x.cpu().double() for x in (r,n,bank,cp,q)]
    for t in range(6):
        keys=[rr[1,4+i%128] if i<131 else nn[0,i-131] for i in range(131+t-127,132+t)]
        for i in ([0,32,64,65,66,67,88] if rat else []):
            if i>=(132+t)//rat:continue
            if i>=131//rat:keys.append(cc[0,i-131//rat]);continue
            if i//32>=3:continue
            page=int(pt.cpu()[1,i//32]);
            if page>=0:keys.append(bb[page,i%32])
        k=torch.stack(keys);scores=qq[0,t]@k.T/512**.5;probs=torch.cat([scores,sink.cpu().double()[:,None]],1).softmax(1)[:,:-1];ref[0,t]=probs@k
    ck('attention ratio '+str(rat),y,ref,.002)
fq=torch.randn(160,64).cuda();x=rand(2,6,5120);tf=torch.empty(2,6,64,device='cuda');gf=torch.empty_like(tf);wide=torch.empty_like(x,dtype=torch.float32)
run('dec_source_prepare',x,fq,sl,st,ac,tf,gf,wide,2,2,2,160,1);ck('token phase',tf[0],fq[131:137]);ck('group phase',gf[0],fq[[130,132,134,0,0,0]]);ck('inactive phase',tf[1],fq[0]);ck('wide',wide,x)
v=torch.randn(2,6,512).cuda();g=torch.randn_like(v);cv=torch.randn(2,4,512).cuda();cg=torch.randn_like(cv);o=rand(2,6,512);run('dec_source_pool',v,g,cv,cg,sl,st,ac,o,2,2,2);ref=torch.zeros_like(o).cpu();vs=torch.cat([cv[1,2:3],v[0,:5]]).cpu().double().reshape(3,2,512);gs=torch.cat([cg[1,2:3],g[0,:5]]).cpu().double().reshape(3,2,512);ref[0,:3]=(vs*gs.softmax(1)).sum(1);ck('odd carry pool',o,ref,.008)
for size,e4 in ((16,1),(32,0)):
    x=rand(6,512);y=torch.empty_like(x);run('dec_source_fp4',x,y,6,512,size,e4);a=x.cpu().double().reshape(-1,size);m=a.abs().amax(1,keepdim=True);s=(m.clamp_min(.01171875)/6).to(torch.float8_e4m3fn).double() if e4 else (2**torch.ceil(torch.log2(m.clamp_min(7.0529661e-38)/6)));z=a.abs()/s;levels=torch.tensor([0,.5,1,1.5,2,3,4,6]);dif=(z[:,:,None]-levels).abs();choose=dif.argmin(-1);tie=dif.gather(-1,(choose+1).clamp_max(7)[:,:,None]).squeeze(-1)==dif.amin(-1);choose+=tie&(choose%2==1)&(choose<7);ck('fp4 '+str(size),y,(levels[choose]*s*a.sign()).reshape_as(x).bfloat16())

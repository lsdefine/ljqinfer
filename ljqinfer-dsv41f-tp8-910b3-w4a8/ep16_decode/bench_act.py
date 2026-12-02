import torch,torch_npu,time,statistics
from ep16_decode.act import act
from ops.prefill.native import ops
torch.npu.set_device(0);dev='npu:0';torch.manual_seed(181);N=1152;K=2304
for m in (0,1,72,160,1152):
 x=torch.randn(N,2*K,device=dev,dtype=torch.float16);x[m:]=float('nan');x[0,:]=0;pr=torch.rand(N,device=dev);cnt=torch.zeros(24,dtype=torch.int64,device=dev);cnt[0]=m;keep=torch.arange(N,device=dev)[:,None]<m
 def old():
    g,u=x.bfloat16().float().chunk(2,dim=1);a=(torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)*pr[:,None]).bfloat16();return ops.dynamic_quant(torch.where(keep,a,0))
 ref,sc=old(); gs=[]
 for b in (0,12,24,32,40):
    graph=torch.npu.NPUGraph();torch.npu.synchronize()
    with torch.npu.graph(graph):q,s=act(x,pr,cnt,b) if b else old()
    graph.replay();torch.npu.synchronize()
    if m and b:
        qa=q[:m].cpu().int();qr=ref[:m].cpu().int();sa=s[:m].cpu();sr=sc[:m].cpu();diff=(qa-qr).abs();print('ERR',m,b,diff.max().item(),(diff!=0).float().mean().item(),(sa-sr).abs().max().item(),flush=True);assert torch.isfinite(sa).all() and diff.max()<=2 and (diff!=0).float().mean()<0.01;torch.testing.assert_close(sa,sr,rtol=.009,atol=1e-6)
    gs.append((b,graph,q,s))
 times={b:[] for b,*_ in gs}
 for turn in range(4):
    for b,g,*_ in (gs[::-1] if turn%2 else gs):
        torch.npu.synchronize();start=time.perf_counter()
        for _ in range(64):g.replay()
        torch.npu.synchronize();times[b].append((time.perf_counter()-start)*1e6/64)
 print('ACT_US',m,{b:round(statistics.median(v),2) for b,v in times.items()},flush=True)

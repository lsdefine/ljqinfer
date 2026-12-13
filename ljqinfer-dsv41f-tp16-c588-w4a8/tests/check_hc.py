import json, torch
from ops.prefill import hc_native as h
torch.manual_seed(10013)
n=128; y=torch.randn(n,5120,dtype=torch.bfloat16);v=torch.randn(n,4,5120,dtype=torch.bfloat16);p=torch.randn(n,4);c=torch.rand(n,4,4)
a=h.finish(*(x.cuda() for x in (y,v,p,c))).float().cpu();ref=(c.double().transpose(1,2) @ v.double()+p.double()[:,:,None]*y.double()[:,None,:]).bfloat16().float();torch.testing.assert_close(a,ref,rtol=.008,atol=2e-6)
z=torch.randn(n,24);s=torch.randn(3);b=torch.randn(24);eps=1e-6
outputs=h.gates(z.cuda(),s.cuda(),b.cuda(),eps);z=z.double();a0=(z[:,:4]*s[0]+b[:4]).sigmoid()+eps;b0=2*(z[:,4:8]*s[1]+b[4:8]).sigmoid();c0=(z[:,8:]*s[2]+b[8:]).view(-1,4,4).softmax(-1)+eps
for i in range(20):
    if i:c0=c0/(c0.sum(-1,keepdim=True)+eps)
    c0=c0/(c0.sum(-2,keepdim=True)+eps)
errs=[]
for got,want in zip(outputs,(a0,b0,c0)):
    got=got.cpu().double();torch.testing.assert_close(got,want,atol=4e-7,rtol=2e-6);errs.append((got-want).abs().max().item())
print(json.dumps(dict(rows=n,finish_max_abs=(a-ref).abs().max().item(),finish_equal=(a==ref).float().mean().item(),gate_max_abs=errs)))

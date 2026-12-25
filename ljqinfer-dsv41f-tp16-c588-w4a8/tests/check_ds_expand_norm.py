"""C588: compare DSpark expand + next collapse/RMS, including BF16 hidden state."""
import torch
from ops.native_lib import library
from model.decode_ops import native


def check(batch):
    norm, draft = library('libdecode_c588.so'), library('libdraft13.so')
    def rand(n, dtype=torch.float32):
        return torch.randn(6*batch, n, device='cuda', dtype=dtype)
    x, r = rand(5120,torch.bfloat16), rand(20480,torch.bfloat16)
    post, comb, pre, weight = rand(4), rand(16), rand(4), rand(5120)[0]
    a, b = torch.empty_like(r), torch.empty_like(r)
    y, z = torch.empty_like(x), torch.empty_like(x)
    def reference():
        native(norm,'dec_hc_expand',(x,r,post,comb,a),batch)
        native(norm,'dec_hc_norm',(a,pre,weight,y),batch,1e-6)
    def candidate():
        native(draft,'dec_ds_expand_norm',(x,r,post,comb,b,pre,weight,z),batch,1e-6)
    for scale in [1.,0.,0.001,50.]:
        x.normal_().mul_(scale)
        reference()
        candidate()
        for old,new in ((a,b),(y,z)):
            assert torch.equal(old.view(torch.int16), new.view(torch.int16)), (batch,scale,(old!=new).sum().item())
    print('exact',batch,flush=True)


if __name__ == '__main__':
    torch.manual_seed(54)
    for batch in (1,2,4,8,16,32):
        check(batch)

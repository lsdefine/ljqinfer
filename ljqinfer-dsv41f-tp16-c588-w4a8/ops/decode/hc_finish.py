from ops.prefill.residual import expand
import torch

def hc_finish(value,shared,residual,post,comb,out,batch):
    rows=batch*6;y=value.reshape(rows,5120)
    if shared is not None:y=y+shared.reshape_as(y).bfloat16().float()
    h=residual.reshape(rows,4,5120);out.reshape_as(h).copy_(expand(y.bfloat16(),h,post.reshape(rows,4),comb.reshape(rows,4,4)))

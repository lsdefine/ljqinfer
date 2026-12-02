import torch, torch.distributed as dist
from .routed import Mesh

def run():
    dist.init_process_group('gloo'); m=Mesh();t=16*6
    for skew in (False,True):
        h=(torch.arange(t*4).reshape(t,4)%19+m.lane*23).float(); ids=(torch.arange(t*6).reshape(t,6)*17+m.lane*29)%(6 if skew else 384); prob=torch.ones(t,6)
        visits=[]
        def f(x,local,w):
            visits.append(len(local));return x*(local+24*m.rank+1).float()[:,None]*w[:,None]
        y=m.routed(h,ids,prob,f); expected=h*(ids+1).sum(1)[:,None]; torch.testing.assert_close(y,expected,rtol=0,atol=0)
        n=torch.tensor(sum(visits));dist.all_reduce(n);assert n.item()==2*t*6
        if m.rank==0:print('B32 Q6 top6 exact; pairs=',int(n),'skew=',skew,flush=True)
    dist.destroy_process_group()
if __name__=='__main__':run()

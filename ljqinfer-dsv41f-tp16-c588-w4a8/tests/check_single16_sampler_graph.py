import os,time,sys,torch,torch.distributed as dist
from ops.decode.sampling import TopPSampler
from ops.tp16_prefill import Parallel16
rank=int(os.environ['OMPI_COMM_WORLD_RANK']);dev=torch.device('cuda',rank);torch.cuda.set_device(dev);dist.init_process_group('gloo',init_method='file://'+sys.argv[2],rank=rank,world_size=16);comm=Parallel16()
try:
 def alloc(shape,dt):return torch.empty(shape,device=dev,dtype=dt)
 z=torch.zeros((6,8080),device=dev);out=alloc((1,6),torch.int64);sampler=TopPSampler(1,alloc,comm,z.new_zeros(1),torch.zeros(1,device=dev,dtype=torch.int32),z.new_zeros(6),out);s=torch.cuda.Stream();torch.cuda.synchronize();dist.barrier()
 with torch.cuda.stream(s):
  sampler.sample(z);s.synchronize();g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g,stream=s):sampler.sample(z)
  for idx in (17,128822,98231):
   z.zero_();
   if rank==idx//8080:z[:,idx%8080]=3
   g.replay();s.synchronize();assert (out==idx).all().item(),(idx,out.tolist())
  t=time.perf_counter();
  for _ in range(30):g.replay()
  s.synchronize();print('SAMPLER_GRAPH',rank,(time.perf_counter()-t)*1000/30,flush=True)
 g.reset();del g;torch.cuda.synchronize();dist.barrier()
finally:comm.close();dist.destroy_process_group()

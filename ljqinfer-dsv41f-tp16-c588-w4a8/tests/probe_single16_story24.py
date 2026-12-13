"""Single request; EP16 FFN with historical dual TP8 or single-world TP16 attention."""
import json,sys,time,os,collections
from pathlib import Path
from contextlib import ExitStack
import torch,torch.distributed as dist
from safetensors import safe_open
from tokenizers import Tokenizer
from model.weights import prepare_rank
from model.engram import EngramHash
from model.past import SlotPool
from model.prefill_build import build_prefill,PrefillParallel
from ops.eptp16_engram import EngramRows
from ops.distributed import bootstrap
root=Path(sys.argv[1]);rank=int(os.environ['OMPI_COMM_WORLD_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
from datetime import timedelta
dist.init_process_group('gloo',timeout=timedelta(minutes=45),store=dist.FileStore(sys.argv[2],16),rank=rank,world_size=16)
comm=ep=None
try:
 tp16 = '--tp16' in sys.argv
 if tp16:
  if '--decode' in sys.argv:raise ValueError('TP16 decode not qualified')
  from ops.tp16_prefill import Parallel16, die_weights, bind_wo
  comm = Parallel16(); ep_sum = comm.sum
 else:
  groups=[dist.new_group(list(range(i,16,2))) for i in (0,1)];comm=PrefillParallel(groups[rank%2]);comm.ep_rank=rank
  lib,ep=bootstrap(None,dev,16,rank)
  def ep_sum(t):
      comm._call('mcclAllReduce',t.data_ptr(),t.data_ptr(),t.numel(),comm._buffer(t),0,ep,torch.cuda.current_stream().cuda_stream)
  comm.ep_sum=ep_sum
 comm.ep_bf16='--bf16' in sys.argv
 if '--probe' in sys.argv:
  for dtype in (torch.float32,torch.bfloat16):
     z=torch.zeros((8192,5120),dtype=dtype,device=dev);z[0,0]=rank;ep_sum(z);torch.cuda.synchronize();assert z[0,0].item()==120
     z.zero_();torch.cuda.synchronize();dist.barrier();t=time.perf_counter();n=200
     for _ in range(n):ep_sum(z)
     torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000/n;print('BARE',rank,str(dtype),ms,z.numel()*z.element_size()/ms/1e6,flush=True)
  sys.exit(0)
 index=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];cfg=json.loads(Path('model/v41_config.json').read_text());ht={};w={}
 # Pack directly to the existing MMA K64 layout; peak temp is one expert projection.
 def hp(x):
     x=x.to(dev).view(torch.uint8);n,k=x.shape;z=torch.empty((2*n,k//2),device=dev,dtype=torch.uint8);a,b=x[:,0::2],x[:,1::2];z[0::2]=(a&15)|((b&15)<<4);z[1::2]=(a>>4)|(b&240);return z.view(2*n,k//64,32).permute(1,0,2).contiguous().view(torch.int32).view(k,2*n//8)
 with ExitStack() as stack:
  readers={}
  def get(k):
     fn=index[k];
     if fn not in readers:readers[fn]=stack.enter_context(safe_open(root/fn,framework='pt'))
     return readers[fn].get_tensor(k)
  groups=collections.defaultdict(list)
  for k in index:
     if k in ('embed.weight','norm.weight','head.weight'):groups[-1].append(k)
     elif k.startswith('layers.') and '.experts.' not in k and '.engram.embed.' not in k:groups[int(k.split('.')[1])].append(k)
  for i in range(-1,40):
     raw={k:get(k) for k in groups[i]};board=prepare_rank(raw,rank//2); local=die_weights(board,rank) if tp16 else board;w.update({k:v.to(dev).contiguous() for k,v in local.items()});del raw,board,local
     if i<0:continue
     stem=f'layers.{i}.ffn';
     for key,k,n in [('w13',5120,4608),('w2',2304,5120)]:
         bank=torch.empty((24,k,n//8),dtype=torch.int32,device=dev);scale=torch.empty((24,n),dtype=torch.float32,device=dev)
         for l in range(24):
             prefix=f'{stem}.experts.{24*rank+l}.';js=[1,3] if key=='w13' else [2];xs=[get(prefix+f'w{j}.weight') for j in js];ss=[get(prefix+f'w{j}.weight_scale').view(-1) for j in js];bank[l].copy_(hp(torch.cat(xs) if len(xs)>1 else xs[0]));scale[l].copy_(torch.cat(ss))
         w[stem+'.'+key+'.weight']=bank;w[stem+'.'+key+'.scale']=scale
     if i in (1,14):
         prefix=f'layers.{i}.engram.embed';table=EngramRows(root/index[prefix+'.weight'],prefix);table.scale=table.exponent;ht[i]=table
     if rank==0:print('mounted',i,flush=True)
 with safe_open(root/'optional/quarot.safetensors',framework='pt') as f:w['engram.rotation']=f.get_tensor('global_rotation')[:32,:32].float().contiguous().to(dev)
 class Tok:
     backend_tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
     def __len__(self):return self.backend_tokenizer.get_vocab_size()
 hashfn=EngramHash(cfg,Tok());past=SlotPool(1,10240,page_tokens=2048,device=dev).configure_default(window_dtype=torch.bfloat16,ckv_dtype=torch.bfloat16,index_dtype=torch.bfloat16);lane=build_prefill(cfg,w,hashfn,ht,device=dev,length=8192,parallel=comm,past=past)
 bind_wo(lane);slot=past.alloc();decode=True
 if decode:
  from model.decode import NativeDecode
  class W(dict):pass
  ww=W(w);ww.rank=rank;ww.device=dev;ww.data=ww
  def owner(routed):
     def ff(x,ids,probabilities,*,local_out,shared_out,shared_done):
         local_out.copy_(routed(x,ids,probabilities,reduce=False));torch.cuda.current_stream().wait_event(shared_done)
         local_out.add_(shared_out)
         ep_sum(local_out);shared_out.zero_()
     return ff
  ex=[owner(b.ffn.routed) for b in lane.blocks];
  dec=NativeDecode(ww,past,parallel=comm,metadata=hashfn,host_tables=ht,capacity=10240,budget_bytes=14*1024**3,batches=(1,),expert_layers=ex,verify_only=True)
  prefix=Tok.backend_tokenizer.encode('Continue the story: When the train stopped at the empty station,').ids;past.ensure(slot,len(prefix)+32);plan=dec.plans[1];st=torch.cuda.Stream();torch.cuda.synchronize();dist.barrier()
  def eager(ids,pos,hist):
     lane.forward(ids,past=past,slot=slot,start=pos,history_tokens=hist);past.set_pos(slot,pos+len(ids));return int(lane.finish_prefill(past=past,slot=slot).logits.argmax())
  with torch.cuda.stream(st),torch.inference_mode():
     ids=[eager(prefix,0,[])];history=prefix.copy()
     for j in range(24):
        nxt=eager(ids[-1:],len(history),history[-3:]);history.append(ids[-1]);ids.append(nxt)
     for offset in (0,6,12,18):
        hist=prefix+ids[:offset];past.release(slot);slot=past.alloc();past.ensure(slot,len(hist)+6);first=eager(hist,0,[]);want=ids[offset+1:offset+7];plan.stage((ids[offset:offset+6],),(slot,),(len(hist),),(1,),(hist[-3:],));plan.prefetch.upload(st);plan.verify();st.synchronize();got=plan.greedy.view(-1).tolist();plan.drain(completed_stream=st.cuda_stream);print('STORY24',rank,offset,first==ids[offset],want,got,flush=True)
  dec.close();torch.cuda.synchronize();dist.barrier()
finally:
 try:
    if ep:torch.cuda.synchronize();lib.mcclCommDestroy(ep)
    if comm:comm.close()
 finally:dist.destroy_process_group()

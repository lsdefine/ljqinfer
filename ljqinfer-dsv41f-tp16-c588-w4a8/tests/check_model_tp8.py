from runtime.topology import configure
configure()
import sys,os,tempfile,time,json,gzip,mmap,hashlib,subprocess,collections,signal
from pathlib import Path
base=Path(sys.argv[1]);run=Path(sys.argv[2]);run.mkdir(parents=True,exist_ok=True)
if 'TP8_VALIDATION_STORE' not in os.environ:
 with tempfile.TemporaryDirectory() as td:
  ps=[]
  try:
   for r in range(8):
    with (run/f'rank{r}.log').open('w') as log:ps.append(subprocess.Popen([sys.executable,'-u',*sys.argv],env=dict(os.environ,LOCAL_RANK=str(r),TP8_VALIDATION_STORE=td+'/store'),stdout=log,stderr=subprocess.STDOUT))
   while any(p.poll() is None for p in ps):
    if any(p.poll() not in (None,0) for p in ps):raise SystemExit(1)
    time.sleep(1)
   sys.exit(int(any(p.returncode for p in ps)))
  finally:
   for p in ps:
    if p.poll() is None:p.terminate()
   for p in ps:p.wait()
import torch,torch.distributed as dist
from contextlib import ExitStack
from safetensors import safe_open
from model.weights import prepare_rank
from model.engram_weights import HostEngram
from model.engram import EngramHash
from model.past import SlotPool
from model.prefill_build import build_prefill,PrefillParallel
from model.decode import NativeDecode
from tokenizers import Tokenizer
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank);dist.init_process_group('nccl',store=dist.FileStore(os.environ['TP8_VALIDATION_STORE'],8),rank=rank,world_size=8);comm=PrefillParallel();c=json.loads(Path('model/v41_config.json').read_text());schema=json.loads(gzip.decompress(Path(Path(sys.argv[4])/'schema.json.gz').read_bytes()));snap=json.loads((Path(sys.argv[4])/'snapshot.json').read_text());assert not snap['unknown'] and not snap['summary']['invalid']
class W(dict):pass
w=W();w.data=w;w.device=dev;w.rank=rank;ht={};pool={};loaded=collections.Counter();groups=collections.defaultdict(list)
for k in schema:groups['.'.join(k.split('.')[:2]) if k.startswith(('layers.','mtp.','vision.blocks.')) else 'global'].append(k)
with ExitStack() as stack:
 readers={}
 def get(k):
  sh,src,dt,shape=schema[k];dt={'F32':torch.float32,'BF16':torch.bfloat16,'I8':torch.int8}[dt];shape=tuple(shape)
  if src=='real':
   if sh not in readers:readers[sh]=stack.enter_context(safe_open(base/sh,framework='pt',device='cpu'))
   t=readers[sh].get_tensor(k)
  else:
   val=0 if k.endswith(('weight_offset','quant_bias')) or '.engram.embed.' in k else 1 if dt==torch.int8 or 'norm.weight' in k else .001;key=(dt,shape,val)
   if key not in pool:
    if '.engram.embed.' in k:
     import math
     buf=mmap.mmap(-1,math.prod(shape)*torch.empty((),dtype=dt).element_size());pool[key]=torch.frombuffer(buf,dtype=dt).reshape(shape)
    else:pool[key]=torch.full(shape,val,dtype=dt)
   t=pool[key]
  assert t.shape==shape and t.dtype==dt;return t
 for g,keys in groups.items():
  raw={k:get(k) for k in keys};
  if g in [f'layers.{i}' for i in c['engram_layer_ids']]:ht[int(g.split('.')[1])]=HostEngram(raw.pop(g+'.engram.embed.weight'),raw.pop(g+'.engram.embed.scale'))
  packed=prepare_rank(raw,rank);w.update({k:v.to(dev).contiguous() for k,v in packed.items()});loaded.update(schema[k][1] for k in keys);del raw,packed;print('mounted',g,dict(loaded),torch.cuda.memory_allocated(dev),flush=True)
rot=base/'optional/quarot.safetensors';w['engram.rotation']=(safe_open(rot,framework='pt').get_tensor('global_rotation')[:32,:32].float().contiguous() if rot.exists() else torch.eye(32)).to(dev);assert sum(loaded.values())==len(schema)
if sys.argv[3]=='prefill':
    import model.prefill_block as pb,model.prefill_layer as pl,model.prefill_attention as pa,model.prefill_ced as pc,ops.prefill.moe as moe
    from collections import defaultdict
    class Tok:
     def __init__(self):self.backend_tokenizer=Tokenizer.from_file(str(base/'tokenizer.json'))
     def __len__(self):return self.backend_tokenizer.get_vocab_size()
    hashfn=EngramHash(c,Tok());tokens=[812,679,912,33,128,75,409,15]
    active=[None];events=[];patches=[]
    def hook(obj,name,tag,block=False):
     old=getattr(obj,name);patches.append((obj,name,old))
     def wrapped(*a,**kw):
      prior=active[0]
      if block:active[0]=(a[0].layer,len(a[1]))
      layer=active[0]
      if layer is None or not block and layer[0] not in (2,22):return old(*a,**kw)
      b=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);b.record()
      try:return old(*a,**kw)
      finally:e.record();events.append((layer,tag,b,e));active[0]=prior
     setattr(obj,name,wrapped)
    for n in (1024,4096,8192):
     past=SlotPool(1,max(2048,n),page_tokens=2048,device=dev).configure_default(window_dtype=torch.bfloat16,ckv_dtype=torch.bfloat16,index_dtype=torch.bfloat16)
     lane=build_prefill(c,w,hashfn,ht,device=dev,length=n,parallel=comm,past=past);samples=[]
     for it in range(4):
      if it==3:
       for ob,k,tag in [(pb.PrefillBlock,'__call__','block'),(pb.PrefillBlock,'_prepare','hc_prepare'),(pb,'hc_finish','hc_finish'),(pl.PrefillAttention,'__call__','attention'),(pa,'index_select','index_select'),(pa,'sparse_attention','sparse_attention'),(pc.a,'select','index_select'),(pc.a,'attend','sparse_attention'),(moe.PrefillMoE,'__call__','moe'),(moe.PackedRouted,'__call__','routed'),(comm,'_call','collective')]:hook(ob,k,tag,tag=='block')
       for idx in (2,22):
        for ob,k in [(lane.blocks[idx].attention,'lin'),(lane.blocks[idx].ffn,'linear')]:hook(ob,k,'projection')
      slot=past.alloc();past.ensure(slot,n);prompt=tokens*(n//len(tokens));torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize();t=time.perf_counter();lane.forward(prompt,past=past,slot=slot,start=0);past.set_pos(slot,n);o=lane.finish_prefill(past=past,slot=slot);torch.cuda.synchronize();samples.append(time.perf_counter()-t);assert torch.isfinite(o.logits).all() and torch.isfinite(o.main_hidden).all();past.release(slot)
      ms=defaultdict(float)
      for (layer,rows),tag,b,e in events:ms[f'{layer}/{rows}/{tag}']+=b.elapsed_time(e)
      (run/f'bench{n}-{rank}.json').write_text(json.dumps(dict(samples=samples,events=ms)));print(n,it,samples[-1],flush=True)
     for ob,k,old in reversed(patches):setattr(ob,k,old)
     patches.clear();events.clear();lane.close();del lane,past;torch.cuda.empty_cache()
    comm.close();dist.destroy_process_group()
elif sys.argv[3] in ('bilingual','pair','graph','eager','snapshot-graph','snapshot-eager','frozen-graph','frozen-eager','independent-graph','independent-eager'):
    from server.encoding_dsv41 import encode_messages
    missing = {k for k,v in schema.items() if v[1] != 'real'}
    allowed = {f'layers.{i}.engram.embed.{s}' for i in (1,14) for s in ('weight','scale')}
    assert missing in (set(),allowed) and len(schema)==187076 and rot.exists()
    assert loaded['real']==len(schema)-len(missing)
    class Tok:
        def __init__(self): self.backend_tokenizer=Tokenizer.from_file(str(base/'tokenizer.json'))
        def __len__(self): return self.backend_tokenizer.get_vocab_size()
    tok=Tok(); hashfn=EngramHash(c,tok)
    past=SlotPool(1,512,page_tokens=2048,device=dev).configure_default(window_dtype=torch.bfloat16,ckv_dtype=torch.bfloat16,index_dtype=torch.bfloat16)
    pre=build_prefill(c,w,hashfn,ht,device=dev,length=128,parallel=comm,past=past)
    dec=NativeDecode(w,past,parallel=comm,metadata=hashfn,host_tables=ht,capacity=512,budget_bytes=55*1024**3,batches=(1,));
    snapshots=[]
    snapmode=sys.argv[3].startswith('snapshot-')
    if snapmode:
        for layer in dec.plans[1].layers:
            x=layer.am['x'];dst=torch.empty_like(x);snapshots.append(dst);original=layer.execute
            def observed(*args,x=x,dst=dst,original=original):
                dst.copy_(x);return original(*args)
            layer.execute=observed
    dec.capture()
    def digest(x):return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    frozen=sys.argv[3].startswith('frozen-')
    observe_layers=frozen or sys.argv[3].startswith('independent-')
    if observe_layers:
        from model.prefill_block import PrefillBlock
        layer_hashes={}
        original_block=PrefillBlock.__call__
        def observe(block,h,pre,state):
            inputs=[digest(h),digest(pre)]
            result=original_block(block,h,pre,state)
            layer_hashes[str(block.layer)]=inputs+[digest(x) for x in result]
            return result
        PrefillBlock.__call__=observe
    @torch.inference_mode()
    def frozen_state(out):
        state={'logits':out.logits,'hidden':out.main_hidden,'pages':past.pt.table}
        for layer,w in past.windows.items():state[f'win{layer}']=w.main_kv
        for layer,v in past.sources.items():
            state[f'kv{layer}']=v.ckv_pool.data;state[f'idx{layer}']=v.index_pool.data
            if v.kv_state is not None:
                state[f'carry{layer}']=v.kv_state;state[f'score{layer}']=v.score_state
        path=run.parent/f'frozen-{rank}.pt'
        if sys.argv[3]=='frozen-graph':torch.save({k:v.cpu() for k,v in state.items()},path)
        else:
            ref=torch.load(path,map_location='cpu',weights_only=True);assert ref.keys()==state.keys() and torch.equal(state['pages'].cpu(),ref['pages'])
            for k,v in state.items():v.copy_(ref[k])
        torch.cuda.synchronize(dev)
    def generate(ids, *, steps=None, limit=None, send=None, eos=None):
        slot=past.alloc(); history=list(ids); trace=[]; timings=[]; reason='max_tokens'; start=time.perf_counter()
        try:
            past.ensure(slot,len(ids));pre.forward(ids,past=past,slot=slot,start=0);past.set_pos(slot,len(ids));out=pre.finish_prefill(past=past,slot=slot)
            assert len(pre.blocks)==40 and torch.isfinite(out.logits).all() and torch.isfinite(out.main_hidden).all()
            if observe_layers:
                (run/f'prefill-{rank}.json').write_text(json.dumps(dict(layers=layer_hashes,outputs=[digest(out.logits),digest(out.main_hidden)])))
            if frozen: frozen_state(out)
            if snapmode: evidence={'prefill':[digest(out.logits),digest(out.main_hidden)],'steps':[]}
            st=torch.cuda.current_stream(dev);anchor=dec.sample_prefill(out.logits,0.,producer_stream=st);dec.seed_prefill(slot=slot,anchor=anchor,main_hidden=out.main_hidden,producer_stream=st)
            if send:send(dict(type='prefill',metrics=dict(input_tokens=len(ids),model_prefill_seconds=time.perf_counter()-start)))
            while steps is None or len(timings)<steps:
                past.ensure(slot,past.pos[slot]+6);t=time.perf_counter();plan=dec.begin(slots=[slot],history_tokens=[history[-3:]],temps=[0.]);proposed=list(plan.host_views['tokens'][0]);dec.verify();dec.commit();rows=dec.finish();
                if snapmode:
                    evidence['steps'].append(dict(proposal=list(map(int,proposed)),receipt=rows[0],layers=[digest(x) for x in snapshots],logits=digest(plan.head.logits)));(run/f'snapshot-{rank}.json').write_text(json.dumps(evidence))
                timings.append((time.perf_counter()-t)*1000);accepted=list(map(int,proposed[:rows[0][2]]));assert accepted
                if limit is not None:accepted=accepted[:limit-len(history)+len(ids)]
                if eos in accepted:accepted=accepted[:accepted.index(eos)+1];reason='semantic_eos'
                trace.append((accepted,past.pos[slot]));history.extend(accepted)
                if send:send(dict(type='token',token_ids=accepted))
                if reason=='semantic_eos' or limit is not None and len(history)-len(ids)>=limit:break
            if send:send(dict(type='end',reason=reason,decode_steps=len(timings),accepted_tokens=len(history)-len(ids)))
            return history[len(ids):],timings,trace
        finally:dec.release(slot);past.release(slot)
    if sys.argv[3]=='bilingual':
        for lang,prompt in [('zh','为什么白天的天空是蓝色的？请分三句话解释。'),('en','Why does the daytime sky look blue? Explain in three sentences.')]:
            rendered=encode_messages([dict(role='user',content=prompt)],thinking_mode='chat'); ids=tok.backend_tokenizer.encode(rendered,add_special_tokens=False).ids
            gen,steps,_=generate(ids,steps=32); (run/f'{lang}-{rank}.json').write_text(json.dumps(dict(prompt=prompt,rendered=rendered,prompt_ids=ids,output_ids=gen,text=tok.backend_tokenizer.decode(gen,skip_special_tokens=False),step_ms=steps,missing=sorted(missing),loaded=dict(loaded)),ensure_ascii=False,indent=2));print('completed',lang,len(gen),flush=True)
        dec.close();pre.close();comm.close();dist.destroy_process_group()
    else:
        ids=tok.backend_tokenizer.encode(encode_messages([dict(role='user',content='Explain how rainbows form.')],thinking_mode='chat'),add_special_tokens=False).ids
        p=dec.plans[1]; names=('graph','seed_graph','draft_graph','sample_graph'); graphs=[getattr(p,n) for n in names]
        class Direct:
            def __init__(self,f): self.replay=f
        def execute(mode):
            if mode.endswith('eager'):
                for n,f in zip(names,(p.verify,p.seed,p.propose,p.sample)):setattr(p,n,Direct(f))
            count=4 if snapmode else 100
            _,times,trace=generate(ids,steps=count)
            assert len(trace)==len(times)==count
            (run/f'{mode}-{rank}.json').write_text(json.dumps(dict(trace=trace,step_ms=times,prompt_ids=ids,loaded=dict(loaded))))
            return times,trace
        equal=[True]
        if sys.argv[3]=='pair':
            t,ref=execute('graph');et,eager=execute('eager');equal=[a==b for a,b in zip(ref,eager)]
            (run/f'pair-{rank}.json').write_text(json.dumps(dict(graph_trace=ref,eager_trace=eager,graph_ms=t,eager_ms=et,equal=equal)))
        else:execute(sys.argv[3])
        for n,g in zip(names,graphs):setattr(p,n,g)
        dec.close();pre.close();comm.close();dist.destroy_process_group();assert all(equal)
else:raise ValueError('expected prefill, bilingual or pair')

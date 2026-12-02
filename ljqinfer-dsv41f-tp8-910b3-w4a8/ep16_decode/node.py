import os,time,statistics
import torch,torch_npu,torch.distributed as dist
from strategy.decode_worker import CACHE_ROOT,MODEL_ROOT,allocate_past
from model.checkpoint_weights import DeviceWeights,HostWeights
from model.prefill_build import PrefillParallel
from model.engram import EngramHash
from model.prefill_config import released_config
from model.decode import NativeDecode
from transformers import AutoTokenizer
from .routed import Mesh
from .bank import load_layer
from .expert import Experts
from .sparse import SparseLayer
def live(m,w,past,model,dev):
    import json
    from pathlib import Path
    from strategy.decode_worker import Engine,EngineConfig,Row,ThinkingBudget
    from .lane import DecodeLane
    dst=Path(os.environ['FIXTURE_DIR']);lane=DecodeLane(m,w,past,model);rows=[]
    for j in range(16):
        obj=torch.load(dst/f'r{m.rank%8}_{j}.pt',map_location='cpu',weights_only=True);rows.append(lane.admit(obj['closure'],obj['draft'],obj['meta']))
    torch.npu.synchronize();dist.barrier();out=[[] for _ in rows];warm=lane.step(rows)
    for seq,toks in zip(out,warm):seq.extend(toks)
    dist.barrier();start=time.perf_counter();count=0
    for i in range(32):
        adds=lane.step(rows);count+=sum(map(len,adds))
        for seq,toks in zip(out,adds):seq.extend(toks)
    elapsed=time.perf_counter()-start;t=torch.tensor(elapsed,device=dev);dist.all_reduce(t,op=dist.ReduceOp.MAX);n=torch.tensor(count if m.rank%8==0 else 0,device=dev);dist.all_reduce(n);ref=json.loads((dst/'reference.json').read_text());prefix=[next((k for k,(a,b) in enumerate(zip(row,r)) if a!=b),min(len(row),len(r))) for row,r in zip(out,ref)];
    if m.rank%8==0:print('LIVE',m.rank,'accepted',n.item(),'seconds',t.item(),'tok_s',n.item()/t.item(),'matched',prefix,'ref_len',list(map(len,ref)),flush=True)
    for row in rows:lane.release(row)

@torch.inference_mode()
def main():
    local=int(os.environ['LOCAL_RANK']);torch.npu.set_device(local);dev=torch.device('npu',local);dist.init_process_group('hccl');m=Mesh();probe=torch.ones(1,device=dev);dist.all_reduce(probe);m.gather_pair(probe);dist.all_reduce(probe,group=m.tp);torch.npu.synchronize();para=PrefillParallel(m.tp);w=DeviceWeights(CACHE_ROOT,local,dev);w.manifest['units']=[u for u in w.manifest['units'] if not (u['unit'].startswith('layers.') and u['unit'].endswith('.ffn.experts'))];w.manifest['payload_bytes']=sum(t['nbytes'] for u in w.manifest['units'] for t in u['tensors'].values());w.load();hw=HostWeights(CACHE_ROOT,w.manifest['source_sha256']);cfg=released_config();tok=AutoTokenizer.from_pretrained(MODEL_ROOT,trust_remote_code=True,local_files_only=True);meta=EngramHash(cfg,tok);tables={l:next(v for k,v in hw.engrams.items() if '.%d.'%l in k) for l in cfg['engram_layer_ids']};layers=[]
    for l in range(40):
        layers.append(SparseLayer(m,Experts(load_layer(MODEL_ROOT,l,m.rank),dev)))
        if m.rank%8==0 and l%10==9:print('BANK',l,flush=True)
    past=allocate_past(str(dev),pool_tokens=65536,slots=16,max_seq=65536);model=NativeDecode(w,past,parallel=para,metadata=meta,host_tables=tables,capacity=65536,budget_bytes=int(torch.npu.mem_get_info()[0])-(4<<30),batches=(1,16),expert_layers=layers);dist.barrier();model.capture();plan=model.plans[16];timings=[]
    with torch.npu.stream(model.stream):
        for _ in range(10):
            t=time.perf_counter();plan.graph.replay();model.stream.synchronize();timings.append((time.perf_counter()-t)*1000)
    ts=torch.tensor(timings,device=dev);dist.all_reduce(ts,op=dist.ReduceOp.MAX);print('FULL_VERIFY_DUMMY_B32_MS',m.rank,statistics.median(ts.cpu().tolist()),flush=True);
    if 'FIXTURE_DIR' in os.environ:live(m,w,past,model,dev)
    model.close();para.close();dist.destroy_process_group()
if __name__=='__main__':main()

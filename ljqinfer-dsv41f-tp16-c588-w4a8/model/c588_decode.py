import torch
def prepare(cfg,w,ht,hashfn,past,lane,ep12,rank,dev,comm,*,batches):
    ep_sum=comm.sum
    from model.decode import NativeDecode
    class W(dict):pass
    ww=W(w);ww.rank=rank;ww.device=dev;ww.data=ww
    ww.allow_w8a8 = cfg.get('routed_format') != 'fp4'
    def owner(routed):
       def ff(x,ids,probabilities,*,local_out,shared_out,shared_done):
           ws=routed.workspace;ep_base=(routed.parallel.ep_rank//2)*routed.experts
           assert len(x)%6==0 and local_out.shape==shared_out.shape==(len(x),5120)
           if shared_done is not None: torch.cuda.current_stream().wait_event(shared_done)
           ptr=(shared_out.data_ptr(),*ws.ptrs[1:7],local_out.data_ptr(),ws.ptrs[8])
           rc=ws.run(x.data_ptr(),ids.data_ptr(),probabilities.data_ptr(),*routed.ptrs,*ptr,len(x),routed.experts,ep_base,routed.limit,ws.silu.data_ptr(),torch.cuda.current_stream().cuda_stream)
           if rc:raise RuntimeError(('ep16_routed',rc))
           ep_sum(local_out)
       return ff
    import copy
    from ops.decode.ep16_workspace import DecodeRoutedWorkspace
    # Q6 owns small routed scratch; chunked-prefill keeps its original compact tiles.
    decode_ws=DecodeRoutedWorkspace(dev,cfg['swiglu_limit'],6*max(batches),ep12,fp4=cfg.get('routed_format') == 'fp4');ex=[]
    for idx,block in enumerate(lane.blocks):
       rt=copy.copy(block.ffn.routed);rt.workspace=decode_ws;assert rt.copies==1 and rt.ptrs==tuple(t.data_ptr() for t in rt.bank);ex.append(owner(rt))
    dec=NativeDecode(ww,past,parallel=comm,metadata=hashfn,host_tables=ht,capacity=past.max_seq,budget_bytes=14*1024**3,batches=batches,expert_layers=ex,verify_only=False)
    with torch.inference_mode():
        from model.engram_batch_publish import install
        for plan in dec.plans.values():
            plan.prefetch.same_stream_only=True;install(plan)
        dec.capture()
    return dec

"""Native C588 leaves with the corresponding 910B3 call signatures."""
from ops.c588_abi import call

def rope(x, freqs, *, inverse=False, library=None):
    import torch
    if (x.ndim not in (2,3) or x.dtype!=torch.bfloat16 or freqs.dtype!=torch.float32 or freqs.ndim!=3 or freqs.shape[0]!=x.shape[0] or freqs.shape[2]!=2): raise ValueError('unexpected rope geometry')
    m,d=x.shape[0],x.shape[-1];h=x.shape[1] if x.ndim==3 else 1
    y=x.contiguous().clone();call('ljq_table_rot',(y,freqs),(m,h,d,2*freqs.shape[1],int(inverse)),library);return y

def qdq(x, kind, *, library=None):
    import torch
    if x.dtype!=torch.bfloat16 or x.numel()%32:raise ValueError('BF16 blocks of 32 required')
    if kind=='local':
        if x.numel()%512:raise ValueError('local kernel requires whole 512 rows')
        y=x.contiguous().clone()
        if y.numel():call('ljq_qdq',(y,),(y.numel()//512,),library)
    else:
        width={'index':32,'compressed':16}[kind];y=torch.empty_like(x)
        call('ljq_fp4',(x,y),(x.numel(),width),library)
    return y

def compress(values, scores, cv, cs, start, *, library=None):
    import torch
    if values.ndim!=2 or values.shape!=scores.shape or not 0<=start<2**31-len(values):raise ValueError('compress shape/start')
    m,d=values.shape
    if not 0<d<=512 or d%8 or cv.numel()!=4*d or cs.numel()!=4*d or any(a.dtype!=torch.float32 for a in (cv,cs,values,scores)):raise ValueError('FP32 four-row carries required')
    y=values.new_empty(((start%2+m)//2,d));call('ljq_fold',(values,scores,cv,cs,y),(start,m,d),library);return y

def frequencies(table, positions, *, library=None):
    import torch
    if table.ndim!=3 or table.shape[2]!=2 or table.dtype!=torch.float32 or positions.ndim!=1 or positions.dtype!=torch.int64:raise ValueError('frequency table shape')
    y=table.new_empty((len(positions),*table.shape[1:]));call('ljq_freqs',(table,positions,y),(len(positions),table.shape[1]*2),library);return y


def select(q, weight, keys, positions, valid, *, ratio, total_heads, parallel, workspace, topk=512, candidates=None, make_candidates=False, library=None, start=None):
    """Eager encoder selection; bounded query slices, deterministic key-ID ties."""
    import torch
    if candidates is not None or make_candidates: raise NotImplementedError('CED candidate block selection')
    if ratio not in (1,2) or q.shape[:2]!=weight.shape or q.shape[-1]!=keys.shape[-1]: raise ValueError('index geometry')
    out=torch.full((len(q),topk),-1,dtype=torch.long,device=q.device)
    limit=torch.minimum((positions+1)//ratio,valid)
    if len(keys)<=topk:
        ids=torch.arange(len(keys),device=q.device)
        out[:,:len(keys)]=torch.where(ids[None,:]<limit[:,None],ids,-1);return out
    if (topk == 512 and q.is_cuda
            and q.shape[1] == 2 and q.shape[-1] % 16 == 0
            and q.dtype == keys.dtype == torch.bfloat16 and getattr(parallel,'world',1) == 16):
        from .long32_select import select_index
        return select_index(q,weight,keys,limit,out,parallel=parallel,ratio=ratio,start=start)
    ids=torch.arange(len(keys),device=q.device)
    tile = 16 if len(q)<=128 else min(512,max(16,(8*1024*1024)//(q.shape[1]*len(keys))))
    native = q.is_cuda and len(q)>=256 and q.dtype==keys.dtype==torch.bfloat16 and q.shape[-1]%16==0 and getattr(parallel,'world',1)==16
    kt = None if native else keys.float().T
    for i in range(0,len(q),tile):
        qc=q[i:i+tile]
        # Score only the causal prefix. Future keys must not change GEMM/reduction geometry.
        width=len(keys) if start is None else min(len(keys),max(1,(start+i+len(qc))//ratio))
        prefix=ids[:width]
        if width<=topk:
            out[i:i+len(qc),:width]=torch.where(prefix[None,:]<limit[i:i+len(qc),None],prefix,-1);continue
        if native:
            import ctypes as C
            from pathlib import Path
            if not hasattr(select,'_idx'):select._idx=C.CDLL(str(Path(__file__).resolve().parents[2]/'build/libidx7.so'))
            qq=qc.contiguous(); kk=keys.contiguous(); z=torch.empty((*qc.shape[:2],width),device=q.device,dtype=torch.float32);P=C.c_void_p
            rc=select._idx.index7(*(P(a.data_ptr()) for a in (qq,kk,z)),qc.shape[0]*qc.shape[1],width,qc.shape[-1],P(torch.cuda.current_stream(q.device).cuda_stream))
            if rc:raise RuntimeError(('index score launch',rc))
            sc=(z.clamp_min_(0)*weight[i:i+tile,:,None].float()).sum(dim=1)
            parallel.sum(sc)
        else:
            sc=((qc.float() @ kt[:,:width].contiguous()).clamp_min_(0)*weight[i:i+tile,:,None].float()).sum(dim=1);parallel.sum(sc)
        sc.masked_fill_(prefix[None,:]>=limit[i:i+tile,None],float('-inf'));picked=torch.argsort(sc,dim=-1,descending=True,stable=True)[:,:topk];out[i:i+tile]=torch.where(picked<limit[i:i+tile,None],picked,-1)
    return out


def attend(q, local, bank, selected, positions, meta, sink, *, ratio, library=None):
    """Correctness path: FP32 scores/PV, sink in denominator only; no dense T x T matrix."""
    import torch
    if 0<len(q)<=8 and q.shape[-1]==512:
        b=bank if ratio else local;ids=selected.long() if ratio else positions
        if q.dtype!=torch.bfloat16 or local.dtype!=q.dtype or b.dtype!=q.dtype or q.ndim!=3 or local.ndim!=2 or b.ndim!=2 or local.shape[1]!=512 or b.shape[1]!=512 or positions.shape!=(len(q),) or meta.numel()!=2 or sink.numel()!=q.shape[1] or any(t.dtype!=torch.int64 for t in (ids,positions,meta)) or (ratio and (ids.ndim!=2 or ids.shape[0]!=len(q))):raise ValueError('short attention geometry/dtype')
        y=torch.empty_like(q);call('ljq_shortatt',(q,local,b,ids,positions,meta,sink.float(),y),(*q.shape,len(local),len(b),ids.shape[1] if ratio else 0,ratio),library);return y
    from .direct_flash import attend as native_attend
    native=native_attend(q,local,bank,selected,positions,meta,sink,ratio)
    if native is not None:return native
    # Encoder/CED contiguous queries end exactly at the last local KV row.
    # Never duplicate a 640x512 KV matrix per query: a query tile shares the
    # local band and bank. Selected IDs are unique (select's contract).
    if q.is_cuda and len(q)>128 and len(local) in (len(q),len(q)+127) and (not ratio or len(bank)<=4096):
        head=q.shape[1];d=q.shape[-1];n=len(q);shift=len(local)-n;outputs=[]
        keys=local.float();bk=bank.float() if ratio else None
        for i in range(0,n,64):
            z=q[i:i+64].float();m=len(z);p=positions[i:i+m,None];lo=max(0,shift+i-127);hi=shift+i+m
            lk=keys[lo:hi];abspos=torch.arange(lo,hi,device=q.device)[None,:]+meta[0]
            ok=(abspos>=0)&(abspos<=p)&(abspos>=p-127);scores=(z.flatten(0,1) @ lk.T).view(m,head,-1)*d**-.5
            scores.masked_fill_(~ok[:,None,:],float('-inf'));kv=lk
            if ratio:
                ids=selected[i:i+m];valid=(ids>=0)&(ids<len(bk))&(ids<meta[1])&(ids<(p+1)//ratio)
                mask=torch.zeros((m,len(bk)+1),device=q.device,dtype=torch.bool);mask.scatter_(1,torch.where(valid,ids,len(bk)),True)
                extra=(z.flatten(0,1) @ bk.T).view(m,head,-1)*d**-.5;extra.masked_fill_(~mask[:,None,:-1],float('-inf'))
                scores=torch.cat((scores,extra),-1);kv=torch.cat((lk,bk))
            prob=torch.cat((scores,sink.float().reshape(1,head,1).expand(m,-1,-1)),-1).softmax(-1)
            outputs.append((prob[:,:,:-1].reshape(m*head,-1) @ kv).reshape(m,head,d).to(q.dtype))
        return torch.cat(outputs)
    rows=[];idx=torch.arange(128,device=q.device)-127
    step=1 if len(q)<=8 else 8
    for i in range(0,len(q),step):
        pos=positions[i:i+step,None];absolute=pos+idx;li=absolute-meta[0];valid=(absolute>=0)&(li>=0)&(li<len(local));k=local[li.clamp(0,len(local)-1)]
        if ratio:
            selected_i=selected[i:i+step];ok=(selected_i>=0)&(selected_i<meta[1])&(selected_i<(pos+1)//ratio);valid=torch.cat((valid,ok),dim=1);k=torch.cat((k,bank[selected_i.clamp(0,len(bank)-1)]),dim=1)
        k=k.float().masked_fill(~valid[:,:,None],0);logits=(q[i:i+step].float()@k.transpose(1,2))*q.shape[-1]**-.5;logits.masked_fill_(~valid[:,None,:],float('-inf'));p=torch.cat((logits,sink.float().view(1,-1,1).expand(len(pos),-1,-1)),dim=-1).softmax(-1);rows.append((p[:,:,:-1]@k).to(q.dtype))
    return torch.cat(rows) if rows else torch.empty_like(q)

import json,sys,time,os,collections
from pathlib import Path
from contextlib import ExitStack
import torch,torch.distributed as dist
from safetensors import safe_open
from tokenizers import Tokenizer
from model.weights import prepare_rank
from model.engram import EngramHash
from model.capacity import allocate_past
from model.prefill_build import build_prefill,PrefillParallel
from ops.eptp16_engram import EngramRows
from ops.prefill.parallel16 import die_weights
def mount(root,rank,dev,comm,limits,chunk):
    index=json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];cfg=json.loads(Path('model/v41_config.json').read_text());ht={};w={}
    import ctypes as C
    ep12=C.CDLL('build/libr23_ordinal.so');ep12.reorder.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p]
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
        raw={k:get(k) for k in groups[i]};board=prepare_rank(raw,rank//2); local=die_weights(board,rank);w.update({k:v.to(dev).contiguous() for k,v in local.items()});del raw,board,local
        if i<0:continue
        stem=f'layers.{i}.ffn';replicas=1;board_id=rank//2;half=rank%2;r0,r1=half*576,(half+1)*576;s0,s1=half*1152,(half+1)*1152
        for key,k,n in [('w13',5120,2304),('w2',1152,5120)]:
            bank=torch.empty((48*replicas,k,n//8),dtype=torch.int32,device=dev);scale=torch.empty((48*replicas,n),dtype=torch.float32,device=dev)
            for l in range(48*replicas):
                prefix=f'{stem}.experts.{48*board_id+l}.'
                if key=='w13':
                    xs=[get(prefix+f'w{j}.weight')[r0:r1] for j in (1,3)]
                    ss=[get(prefix+f'w{j}.weight_scale').view(-1)[s0:s1] for j in (1,3)]
                    bank[l].copy_(hp(torch.cat(xs)));scale[l].copy_(torch.cat(ss))
                else:
                    bank[l].copy_(hp(get(prefix+'w2.weight')[:,s0:s1]));scale[l].copy_(get(prefix+'w2.weight_scale').view(-1))
            assert ep12.reorder(bank.data_ptr(),bank.numel()*bank.element_size()//512,0,torch.cuda.current_stream().cuda_stream)==0
            w[stem+'.'+key+'.weight']=bank;bank._ordinal=True;w[stem+'.'+key+'.scale']=scale
        if i in (1,14):
            prefix=f'layers.{i}.engram.embed';table=EngramRows(root/index[prefix+'.weight'],prefix);table.scale=table.exponent;ht[i]=table
        if rank==0:print('mounted',i,flush=True)
     for i in range(3):
        stem=f'mtp.{i}';raw={k:get(k) for k in index if k.startswith(stem+'.') and '.experts.' not in k};board=prepare_rank(raw,rank//2);local=die_weights(board,rank);w.update({k:v.to(dev).contiguous() for k,v in local.items()});del raw,local,board
        for name,n,k in [('w13',288,5120),('w2',5120,144)]:
           bank=torch.empty((128,n,k),device=dev,dtype=torch.bfloat16)
           for e in range(128):
              pre=f'{stem}.ffn.experts.{e}.'
              if name=='w13':
                 for off,j in enumerate((1,3)):bank[e,off*144:(off+1)*144].copy_(get(pre+f'w{j}.weight').narrow(0,rank*144,144))
              else:bank[e].copy_(get(pre+'w2.weight').narrow(1,rank*144,144))
           w[stem+'.ffn.'+name+'.bf16']=bank
        if rank==0:print('MOUNT_DRAFT',i,flush=True)
    with safe_open(root/'optional/quarot.safetensors',framework='pt') as f:w['engram.rotation']=f.get_tensor('global_rotation')[:32,:32].float().contiguous().to(dev)
    class Tok:
        backend_tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
        def __len__(self):return self.backend_tokenizer.get_vocab_size()
    hashfn=EngramHash(cfg,Tok());past=allocate_past(dev,slots=limits.slots,max_seq=limits.max_seq,pool_tokens=limits.pool_tokens);lane=build_prefill(cfg,w,hashfn,ht,device=dev,length=chunk,capacity=past.max_seq,parallel=comm,past=past)
    return cfg,w,ht,hashfn,past,lane,ep12

def bind_numa(rank):
 import os,pathlib,subprocess,re
 cards=re.findall(r'GPU#\d+\s+MXC588\s+(\S+)',subprocess.check_output(['mx-smi','--show-pcie'],text=True));assert len(cards)==8
 nodes=[int(pathlib.Path('/sys/bus/pci/devices',b,'numa_node').read_text()) for b in cards for _ in range(2)];node=nodes[rank];ranks=[r for r,n in enumerate(nodes) if n==node];s=pathlib.Path(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip();cp=[]
 for g in s.split(','):
  a,*b=map(int,g.split('-'));cp+=list(range(a,(b[0] if b else a)+1))
 cp=sorted(set(cp)&os.sched_getaffinity(0));slice=cp[ranks.index(rank)::len(ranks)];assert slice;os.sched_setaffinity(0,slice);print(f'CPUBIND rank={rank} node={node} cpus={slice[0]}-{slice[-1]} count={len(slice)}',flush=True)
def serve():
    import os, sys, queue, torch
    import torch.distributed as dist
    from pathlib import Path
    from datetime import timedelta
    from strategy import decode_worker as sched
    from ops.prefill.parallel16 import Parallel16, bind_wo
    from model.c588_loader import mount
    from model.c588_decode import prepare
    from model.cold import RestoreWorkspace
    from model.vision_runtime import load_vision
    from strategy.command_channel import command_channel
    root, store = Path(sys.argv[1]), sys.argv[2]
    rank = int(os.environ['OMPI_COMM_WORLD_RANK']); bind_numa(rank)
    torch.cuda.set_device(rank); device=torch.device('cuda',rank)
    world = sched.RANKS_PER_NODE
    rendezvous = dist.FileStore(store, world)
    dist.init_process_group('gloo', store=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(minutes=30))
    with torch.inference_mode():
        eng=sched.Engine(sched.EngineConfig(str(root),rank)); comm=Parallel16();comm.ep_bf16=False
        cfg,w,ht,hasher,past,lane,ep=mount(root,rank,device,comm,eng.config,sched.CHUNK)
        print(f'BOOT_PREFILL_READY rank={rank}',flush=True)
        bind_wo(lane); dec=prepare(cfg,w,ht,hasher,past,lane,ep,rank,device,comm,batches=sched.DECODE_BATCHES)
        free,total=torch.cuda.mem_get_info(device)
        print(f'BOOT_CAPTURED rank={rank} free={free}',flush=True)
        eng.tp=comm;eng.past=past;eng.compute=lane;eng.decode_compute=dec;eng.weights=dec.weights
        eng.prefill_chunk=sched.CHUNK;eng.role='solo';eng.host_index=0
        eng.vision=load_vision(root,device,world=comm.world,rank=rank,all_reduce=comm.sum).allocate_buffers(sched.SLOTS)
        eng.vision.warmup()
        print(f'BOOT_VISION_READY rank={rank}',flush=True)
        eng.restore_workspace=RestoreWorkspace(past,device)
        try:
            with command_channel(rendezvous, rank, world) as exchange_header:
                eng.bind_scheduler(eos_id=cfg.get('eos_token_id', 1), ctrl=dist.group.WORLD,
                                   exchange_header=exchange_header, chunk=sched.CHUNK)
                namespace = ('dsv41f-fp4-' + root.name if cfg.get('routed_format') == 'fp4'
                             else sched.COLD_NAMESPACE)
                eng.bind_cold_cache(budget_bytes=sched.cold_budget_bytes(), namespace=namespace)
                free,total=torch.cuda.mem_get_info(device)
                print(f'BOOT_MEMORY rank={rank} total={total} free={free} pool_tokens={sched.POOL_TOKENS} max_seq={sched.MAX_SEQ}',flush=True)
                # Captures and vision are resident; MCCL peer buffers and variable-shape
                # prefill scratch still grow after READY. Require headroom on every die.
                if free < 6 << 30:
                    raise RuntimeError(f'C588 rank={rank} free={free} below 6 GiB startup reserve; '
                                       'reduce LJQINFER_POOL_TOKENS before serving')
                dist.monitored_barrier(timeout=timedelta(minutes=10))
                if rank == 0:
                    jobs = queue.Queue()
                    sched.serve_rank0(eng, jobs)
                    port = os.getenv('LJQINFER_ENGINE_PORT', '62001')
                    print(f'ENGINE_READY port={port} max_seq={sched.MAX_SEQ} '
                          f'pool_tokens={sched.POOL_TOKENS} cold_align={eng.cold_align}', flush=True)
                    sched.drive(eng, jobs, eng.max_batch)
                    eng.command(sched.OP_STOP)
                else:
                    while eng.command() is not False:
                        pass
        finally:
            dec.close()
            comm.close()
            dist.destroy_process_group()

import os,json,dataclasses,torch,torch.distributed as dist
from transformers import AutoTokenizer
from strategy.decode_worker import bootstrap,MODEL_ROOT
@torch.inference_mode()
def main():
    eng=bootstrap();tok=AutoTokenizer.from_pretrained(MODEL_ROOT,local_files_only=True,trust_remote_code=True);dst=os.environ['FIXTURE_DIR'];lane=int(os.environ['LANE']);rows=[]
    for j in range(16):
        text='The following is a list of consecutive integers starting at %d: '%(10+16*lane+j);ids=tok.encode(text);row=eng.open_row(ids,temp=0.0);rows.append(row);torch.save(dict(meta=dict(tokens=row.tokens,first=row.first,anchor=row.anchor,temp=row.temp,thinking=dataclasses.asdict(row.thinking)),closure=eng.past.export_closure(row.slot),draft=eng.decode_compute.export_draft(row.slot)),f'{dst}/r{eng.rank}_{j}.pt')
    out=[[] for _ in rows]
    for _ in range(6):
        for seq,add in zip(out,eng.step_rows(rows)):seq.extend(add)
    if eng.rank==0:open(dst+'/reference.json','w').write(json.dumps(out));print('FIXTURE_PASS',sum(map(len,out)),flush=True)
    for row in rows:eng.close_row(row)
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()

import os,struct,json,re,sys,collections,gzip,hashlib
from pathlib import Path
base=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
c=json.loads(Path('model/v41_config.json').read_text());index=json.loads((base/'quant_model_weights.safetensors.index.json').read_text())['weight_map'];present={};files={};invalid={};by=collections.defaultdict(set)
for k,v in index.items():by[v].add(k)
for sh,keys in sorted(by.items()):
 f=base/sh
 if not f.is_file():continue
 try:
  with f.open('rb') as fd:
   n=struct.unpack('<Q',fd.read(8))[0];assert 1<=n<64000000;raw=fd.read(n);head=json.loads(raw);size=os.fstat(fd.fileno()).st_size
  assert all(k in head and 0<=head[k]['data_offsets'][0]<=head[k]['data_offsets'][1]<=size-8-n for k in keys)
  files[sh]=[size,hashlib.sha256(raw).hexdigest()];present.update({k:(head[k]['dtype'],tuple(head[k]['shape'])) for k in keys})
 except (AssertionError,ValueError,struct.error) as ex:invalid[sh]=type(ex).__name__
def family(k):return re.sub(r'(?<=(?:layers)\.)\d+|(?<=mtp\.)\d+|(?<=experts\.)\d+|(?<=blocks\.)\d+','*',k)
fams=collections.defaultdict(set)
for k,v in present.items():fams[family(k)].add(v)
m={};unknown={};derived={};contract={'embed.weight':('BF16',(c['vocab_size'],c['dim']))}
vc=json.loads((base/'config.json').read_text())['vision_config'];h=c['dim'];contract.update({'aligner.w1.weight':('BF16',(h,vc['hidden_size']*vc['downsample_ratio']**2)),'aligner.w1.bias':('BF16',(h,)),'mtp.0.main_proj.weight':('BF16',(h,3*h)),'mtp.0.main_norm.weight':('BF16',(h,))})
for layer,rows in zip(c['engram_layer_ids'],c['engram_num_embeddings']):
 for tail,dtype,shape in [('embed.weight','I8',(rows,256)),('embed.scale','F32',(rows,8)),('q_weight','BF16',(4,5120)),('k_weight','BF16',(4,5120)),('wkv.weight','BF16',(25600,6144))]:contract[f'layers.{layer}.engram.{tail}']=(dtype,shape)
for k,sh in index.items():
 v=present.get(k);origin='real' if v else 'family'
 if k in contract and v:assert v==contract[k],(k,v,contract[k])
 if not v and k in contract:v=contract[k];origin='model'
 if not v and len(fams[family(k)])==1:v=next(iter(fams[family(k)]))
 if not v:unknown[k]=list(fams[family(k)]);continue
 m[k]=[sh,origin,*v]
summary=dict(indexed=len(index),real_extent=len(present),numbered_shards=len([s for s in files if '-of-00081' in s]),invalid=invalid,unresolved=len(unknown),unknown_families=sorted(set(map(family,unknown))),sources=dict(collections.Counter(v[1] for v in m.values())))
(out/'schema.json.gz').write_bytes(gzip.compress(json.dumps(m,sort_keys=True,separators=(',',':')).encode(),mtime=0));(out/'snapshot.json').write_text(json.dumps(dict(summary=summary,files=files,unknown=unknown),indent=2));print(json.dumps(summary))

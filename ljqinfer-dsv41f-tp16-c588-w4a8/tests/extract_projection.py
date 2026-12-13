"""Read only completed tensor ranges. Never alter the transfer or call a partial shard complete."""
import hashlib, json, struct, sys
from pathlib import Path
p=Path(sys.argv[1]); idx=json.loads((p/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
def read(key,shape,dtype,limit):
    shard=p/idx[key]; path=shard if shard.exists() else shard.with_suffix(shard.suffix+'.part')
    with path.open('rb') as f:
        length,=struct.unpack('<Q',f.read(8)); h=json.loads(f.read(length))[key]
        assert h['shape']==shape and h['dtype']==dtype
        a,b=h['data_offsets']; assert limit<=b-a
        f.seek(8+length+a); data=f.read(limit); assert len(data)==limit
        print(path.name,key,hashlib.sha256(data).hexdigest(),flush=True);return data
Path('weight.bin').write_bytes(read('layers.0.ffn.experts.0.w1.weight',[1152,5120],'I8',1152*5120))
# 16 real BF16 wkv rows are probe inputs, NOT forward hidden states.
a=read('layers.0.attn.wkv.weight',[512,5120],'BF16',16*5120*2); x=bytearray()
for m in range(16):
    row=[struct.unpack('<f',b'\0\0'+a[j:j+2])[0] for j in range(m*10240,(m+1)*10240,2)]; scale=max(map(abs,row))/127
    x.extend(round(v/scale)&255 for v in row)
Path('x.bin').write_bytes(x)

Path('down.bin').write_bytes(read('layers.0.ffn.experts.0.w2.weight',[2560,2304],'I8',2560*2304))

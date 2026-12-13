"""Build unrounded FP32 core oracle from a frozen source tree (MACA module loaded)."""
from pathlib import Path
import sys,subprocess,tempfile
root=Path(sys.argv[1]);out=Path(sys.argv[2]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    files=[]
    for name,old,new in [('swa','y[t]=b(a/d);y[t+256]=b(v/d)','y[t]=a/d;y[t+256]=v/d'),('sparse','y[t]=bf4(a/den);y[t+256]=bf4(b/den)','y[t]=a/den;y[t+256]=b/den')]:
        s=(root/f'ops/prefill/maca_{name}.cpp').read_text();assert s.count(old)==1
        f=Path(tmp)/f'{name}.cpp';f.write_text(s.replace(old,new));files.append(str(f))
    subprocess.run(['mxcc','-O3','-std=c++17','-x','maca','-offload-arch','native','--maca-path=/opt/maca','-shared','-fPIC',*files,'-lmcblas','-o',str(out)],check=True)

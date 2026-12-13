"""Across-boundary tests with remapped, nonconsecutive source pages during graph replay."""
from contextlib import ExitStack
import json,numpy as np
from model.maca_paging import PageTable,SourceRows
from ops.maca import Lane

def test():
    with ExitStack() as st:
        ls=[st.enter_context(Lane(i)) for i in range(16)];table=PageTable(ls,4,8192,4)
        table.ensure(0,2048);table.ensure(1,2048);table.ensure(0,4096);assert tuple(table.host[0,:2])==(0,2)
        try:table.ensure(2,4096)
        except MemoryError:assert np.all(table.host[2]==-1)
        else:raise AssertionError('budget')
        for ratio,width in ((2,512),(1,128)):
            pool=SourceRows(table,ratio,width);n=2048//ratio
            slots=np.array([0,0,1,1],np.int32);rows=np.array([n-1,n,2,-1],np.int32);err=np.zeros(1,np.int32)
            cases=[]
            for i,l in enumerate(ls):
                def upload(a):
                    d=l.buffer(a.nbytes);l.copy(d,a.ctypes.data,a.nbytes,1);return d
                a=np.arange(4*width,dtype=np.uint16).reshape(4,width)+i; x=upload(a);y=l.buffer(a.nbytes);si=upload(slots);ri=upload(rows);e=upload(err)
                def submit():pool.run(i,x,si,ri,4,True,e);pool.run(i,y,si,ri,4,False,e)
                graph=l.capture(submit);cases.append((a,x,y,si,ri,e,graph))
            for phase in range(2):
                if phase:
                    table.release(0);table.ensure(2,2048);table.ensure(0,4096);assert tuple(table.host[0,:2])==(2,3)
                    rows[:2]=[n,n-1]
                for l,(a,x,y,si,ri,e,graph) in zip(ls,cases):
                    l.select(l.device);a+=phase;l.copy(x,a.ctypes.data,a.nbytes,1);l.copy(ri,rows.ctypes.data,rows.nbytes,1);graph();l.sync(l.stream);got=np.empty_like(a);l.copy(got.ctypes.data,y,a.nbytes,2);l.copy(err.ctypes.data,e,4,2);assert err[0]==0 and not got[-1].any();np.testing.assert_array_equal(got[:3],a[:3]);
                    # Inspect actual pool independently of gather; identical addressing bugs must not cancel.
                    for j in range(3):
                        s,r=slots[j],rows[j];off=(table.host[s,r//n]*n+r%n)*width*2;v=np.empty(width,np.uint16);l.copy(v.ctypes.data,pool.pool[l.device].value+int(off),v.nbytes,2);np.testing.assert_array_equal(v,a[j])
            for slot in (0,1,2):table.release(slot)
            table.ensure(0,2048);table.ensure(1,2048);table.ensure(0,4096)
            print(json.dumps(dict(dies=16,ratio=ratio,width=width,graph_rows=4,remap=True,raw_offsets_verified=True)))
if __name__=='__main__':test()

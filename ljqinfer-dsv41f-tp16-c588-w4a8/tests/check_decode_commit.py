from decode_oracle import *
B=2;R=144;P=16
w=rand(2,6,512);bank=rand(2,P+R,512);k=rand(2,6,512);ks=rand(4,4,512);i=rand(2,6,128);is_=rand(4,4,128);v=rand(2,6,512).float();s=rand(2,6,512).float();vs=rand(2,4,512).float();ss=rand(2,4,512).float();make=lambda x:torch.tensor(x,dtype=torch.int64,device='cuda');desc=make([[0,w.data_ptr(),bank.data_ptr()]+[0]*9,[2]+[x.data_ptr() for x in (k,ks,i,is_,v,s,vs,ss)]+[0]*3]);r=make([[0,7,5,2,1,0,0,0],[1,9,2,5,1,0,0,0]]);p=make([7,9]).int();t=make([[0,1],[2,3]]);c=torch.empty_like(r);targets=[p,bank,ks,is_,vs,ss];ref=[x.cpu().clone() for x in targets]
for err in (106,102,103,105,104,101,0):
    old=r.clone();oldtab=t.clone()
    if err==106:t[1,0]=1
    if err==102:r[1,1]=2
    if err==103:r[1,0]=0
    if err==105:r[0,5]=2
    if err==104:t[0,1]=-1
    if err==101:r[0,2]=7
    run('dec_commit_prefix',r,p,t,desc,c,2,2,4,2,8,R,P,16,1,1);assert c[:,5].tolist()==[err]*2
    if not err:
        for b,(start,n) in enumerate([(7,5),(9,2)]):
            ref[0][b]=start+n
            for j in range(n):ref[1][b,P+(start+j)%R]=w[b,j].cpu();ref[4][b,(start+j)%4]=v[b,j].cpu();ref[5][b,(start+j)%4]=s[b,j].cpu()
            first=start//2
            for row in range(first,(start+n)//2):
                page=int(t[b,row//4]);ref[2][page,row%4]=k[b,row-first].cpu();ref[3][page,row%4]=i[b,row-first].cpu()
    assert all(torch.equal(a.cpu(),z) for a,z in zip(targets,ref));print('commit',err,'PASS');r.copy_(old);t.copy_(oldtab)

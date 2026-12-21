"""Check graph replay, query accumulation, tie handling and random pruning against full searches."""
from review_B import *
from review_graph import impl_eager
from sklearn.metrics import average_precision_score
def main():
    torch.manual_seed(2027)
    rng=np.random.default_rng(2027)
    checked=[];points=[];exact=[]
    for r in [405,2048]:
        ctrl=controls(r,2027,'validation')
        for z in [np.arange(r)<round(.65*r),rng.random(r)>.2,np.ones(r,bool)]:
            masks=match(z,ctrl)
            d=torch.rand(219,r,device=device)
            d[1:50,:]=d[1:50,:].round()
            d[:51,~torch.tensor(z,device=device)]=0.
            use=torch.tensor(masks,device=device)
            q=retrieval(None,d,use)
            want=torch.stack([d[:,mask].topk(3,dim=1,largest=False).values.mean(1) for mask in use])
            assert torch.equal(q,want)
            checked.append(int(q.numel()))
    for n in [479,10103,100001]:
        v=(rng.random(n)<.08).astype(np.int64)
        for ids in [None,qids(n)]:
            w=rng.random((12,n-95 if ids is None else len(ids)),dtype=np.float32)
            w[0]=w[0].round();w[1]=1.
            scores=point_ap(v,w,ids)
            ref=[average_precision_score(v,dense(h,96,n) if ids is None else sparse(h,ids,96,n)) for h in w]
            points.append(float(np.max(np.abs(np.array(scores)-ref))))
    print('shortlist predictions',sum(checked),'ap error',max(points),flush=True)
    assert max(points)<1.e-12
    model=startmodel('R2')
    for d,f in [('A','042_GHL'),('B','142_CATSv2'),('B','129_OPPORTUNITY'),('A','137_CreditCard')]:
        k=next(k for k in records if k[0]=='M' and k[1].startswith(f))
        x,y,q,v,a,c=unit(d,k)
        with np.load(modelpath(d,k,'R2',2027)) as data:
            for name,s,raw in [('queries',qids(len(q)),q),('bank',data['starts'],x)]:
                b=512//x.shape[1]
                got=data[name]
                # Sample two noninitial full batches and the entire residual batch.
                i=np.r_[0:2*b,3*b:4*b,len(s)//b*b:len(s)]
                i=i[i<len(s)]
                orig=impl_eager(model,raw,s[i],device)
                test=graph_encode(model,raw,s[i],device)
                row=dict(batch=b,max_abs=float(np.abs(orig.astype("f")-got[i]).max()),mean_abs=float(np.abs(orig.astype("f")-got[i]).mean()),first_diff=int(np.count_nonzero(orig[:b]!=got[:b])),design=d,file=k[1],variable=name,entries=orig.size,offline_diff=int(np.count_nonzero(orig!=got[i])),
                         graph_diff=int(np.count_nonzero(test!=orig)))
                exact.append(row);print(row,flush=True)
                assert row['graph_diff']==0
    assert all(v['offline_diff']==0 for v in exact)
    dump(out/'gpu_validation.json',dict(predictions=sum(checked),AP_max_abs=max(points),graph=exact,**spec()))
if __name__=='__main__':main()

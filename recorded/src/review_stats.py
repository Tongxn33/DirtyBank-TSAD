"""Cluster inference for synchronized runs. No resampling of seeds or pruning draws."""
import numpy as np
import pandas as pd
from functools import lru_cache
B=10000
@lru_cache(maxsize=64)
def bootstrap(n):
    z=np.random.default_rng(2027).integers(n,size=(B,n))
    return np.array([np.count_nonzero(z==i,axis=1) for i in range(n)],dtype=np.float64).T
def weighted(f,cols,unit):
    if unit=='digest':
        assert (f.groupby('digest').source.nunique()==1).all()
        f=f.groupby(['source','digest'],sort=True,as_index=False)[cols].mean()
    if unit=='source':f=f.groupby('source',sort=True,as_index=False)[cols].mean()
    g=f.groupby('source',sort=True)
    sizes=g.size().to_numpy(dtype=np.float64)
    x=g[cols].sum().to_numpy(dtype=np.float64)
    assert np.isfinite(x).all()
    w=bootstrap(len(sizes))
    m=x.sum(0)/sizes.sum()
    bs=(w@x)/(w@sizes[:,None])
    loo=(x.sum(0)-x)/(sizes.sum()-sizes[:,None]) if len(sizes)>1 else np.full_like(x,np.nan)
    return m,bs,loo,x/sizes[:,None]
def holm(p):
    p=np.array(p,float);idx=np.argsort(p)
    res=np.zeros_like(p)
    res[idx]=np.clip(np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)),0,1)
    return res
def summarize(obs,rep):
    lo,hi=np.percentile(rep,[2.5,97.5])
    p=min(1.,2*(1+min((rep<=0).sum(),(rep>=0).sum()))/(len(rep)+1))
    return dict(mean=float(obs),lo=lo,hi=hi,p=p)
def save(path,rows):
    pd.DataFrame(rows).to_csv(path,index=False,float_format='%.12g')
def effect(f,cols,weight):
    m,bs,loo,groups=weighted(f,cols,weight)
    for i,c in enumerate(cols):
        d=summarize(m[i],bs[:,i])
        if len(groups)==1:d.update(lo=np.nan,hi=np.nan,p=np.nan)
        yield dict(contrast=c,weight=weight,files=len(f),sources=len(groups),**d,
                loso_min=loo[:,i].min(),loso_max=loo[:,i].max(),positive_sources=int((groups[:,i]>0).sum()))

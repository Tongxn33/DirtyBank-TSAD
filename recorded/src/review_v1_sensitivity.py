"""Exploratory reweighting and paired contrasts from unchanged V1 traces."""
from review_data import *
table=tab
root=base
def save(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+".csv"), index=False, float_format="%.10g")
def stats(f):
    # File mean with a 95% marginal percentile interval from 10,000 source resamples.
    assert f.index.is_unique and len(f)>0 and not f.isna().any()
    g=f.groupby(level="source")
    sizes=g.size().to_numpy()
    totals=g.sum().to_numpy()
    picks=np.random.default_rng(2027).integers(len(sizes),size=(10000,len(sizes)))
    b=totals[picks].sum(1)/sizes[picks].sum(1)
    lo,hi=np.percentile(b,[2.5,97.5])
    return dict(n_files=len(f),n_sources=len(sizes),mean=f.mean(),lo=lo,hi=hi)

t=table("final/paired/targets.csv")
keys=["track","split","morph"]
assert len(t)==1917 and not t.duplicated(keys+["file"]).any()
i=table("final/paired/inference.csv").query("metric=='AP'").set_index(keys).sort_index()
assert len(i)==18
np.testing.assert_allclose(i.delta,t.groupby(keys).AP_delta.mean())
np.testing.assert_allclose(i.source_mean,t.groupby(keys+["source"]).AP_delta.mean().groupby(level=keys).mean())
save("B_inference",i.reset_index()[keys+["n","sources","delta","source_mean","loso_min","holm18","holm18_sign"]])
filters=[]
for weight in ["file","source"]:
    x=t if weight=="file" else t.groupby(keys+["source"],as_index=False).mean(numeric_only=True)
    for key,z in x.groupby(keys):
        for method in ["3a","3b-std"]:
            v=z[[method+"_"+f for f in ["delta0","ES_delta20","CS_delta20","reduction","D_dirty","D_filtered"]]].mean()
            a,b,c,r,d,e=v.to_numpy()
            np.testing.assert_allclose([r,r],[b-c,d-e],atol=1e-9)
            filters.append(dict(weight=weight,method=method,**dict(zip(keys,key)),clean=a,ES=b,CS=c,
                                gap_dirty=d,gap_filtered=e,reduction=r,narrow=abs(e)<abs(d),
                                ES_win=b>0,CS_win=c>0,both_win=min(b,c)>0,both_lose=max(b,c)<0))
save("B_filter_effects",filters)
summary=pd.DataFrame(filters).groupby(["weight","method","morph"])[["narrow","ES_win","CS_win","both_win","both_lose"]].sum()
save("B_filter_counts",summary.reset_index())

# Query metric is the bounded score drop in Panel 1, not pointwise AP.
q=pd.concat([pd.read_csv(f) for f in sorted((root/"results/revision/mech_queries").glob("*.csv"))],ignore_index=True)
assert len(q)==213*3*9
q=q[(q.normal_n>0)&~q.cell.str.contains("naive")].copy()
q["morph"]=q.cell.str[:2]
q["arm"]=q.cell.str[3:]
query=[]
for (sp,morph),f in q.groupby(["split","morph"]):
    g=f.groupby(["source","file","arm"])
    assert g.size().eq(3).all() and g.full_n.nunique().eq(1).all()
    v=g[["any_bounded","edge_bounded","full_bounded"]].mean()
    d=v.xs("ES",level="arm")-v.xs("CS",level="arm")
    matched=d.dropna()
    for name,s in [("panel_any",d.any_bounded),("partial_all",d.edge_bounded.dropna()),
                   ("partial_common",matched.edge_bounded),("full_common",matched.full_bounded),
                   ("full_minus_partial_common",matched.full_bounded-matched.edge_bounded)]:
        query.append(dict(split=sp,morph=morph,contrast=name,**stats(s)))
save("B_query_coverage",query)

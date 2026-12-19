"""Audit SWaT top-three identifiers against direct double-precision L2.

The two CPU FlatL2 calls vary only the BLAS threshold. This is a diagnostic
on a small regular grid, not a replacement for the full-batch measurements.
"""
import argparse, hashlib, json
import numpy as np
import pandas as pd
from paths import CLEAN_MANIFEST, RESULTS_DIR, resolve_csv_path
OUT=RESULTS_DIR/'v6/controls/swat_neighbors.csv'
STARTS=(300000,250000,290380,310570)
def run():
    import faiss
    from scipy.spatial.distance import cdist
    from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at
    d=next(x for x in json.loads(CLEAN_MANIFEST.read_text())['splits']['M_Eva'] if x['file'].startswith('172_SWaT_id_2'))
    path=resolve_csv_path(d)
    with path.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    assert h.hexdigest()==d['sha256']
    raw=pd.read_csv(path).iloc[:,:30].astype('float64').ffill().bfill().fillna(0).to_numpy()
    loc,sc=fit_scaler(raw[:200000],'HighBreakdown')
    z=np.clip((raw-loc)/sc,-1e6,1e6).astype('float32')
    bank=flatten_windows_at(z,np.linspace(0,250000-96,50000,dtype=np.int64))
    offset=np.linspace(0,9999,16,dtype=np.int64)
    at=np.concatenate([a+offset for a in STARTS])
    query=flatten_windows_at(z,at)
    faiss.omp_set_num_threads(1)
    ix=faiss.IndexFlatL2(bank.shape[1])
    ix.add(bank)
    prev=faiss.cvar.distance_compute_blas_threshold
    rows=[]
    try:
        for mode,t in [('low',1),('high',10**9)]:
            faiss.cvar.distance_compute_blas_threshold=t
            dist,ids=ix.search(query,3)
            for i,start in enumerate(at):
                rows.append(dict(batch=STARTS[i//16],start=start,threshold=mode,
                            **{f'id{k}':int(ids[i,k]) for k in range(3)}))
    finally:
        faiss.cvar.distance_compute_blas_threshold=prev
    ds=np.empty((len(at),len(bank)),dtype='float64')
    for j in range(0,len(bank),2000):
        ds[:,j:j+2000]=cdist(query,bank[j:j+2000],metric='sqeuclidean')
    for row in rows:
        a=ds[np.flatnonzero(at==row['start'])[0]]
        ref=np.argsort(a,kind='stable')[:4]
        row.update({f'ref{k}':int(ref[k]) for k in range(3)})
        row['d3sq']=a[ref[2]]
        row['d4sq']=a[ref[3]]
        for k in range(3):
            row['sq'+str(k)]=a[row['id'+str(k)]]
    pd.DataFrame(rows).to_csv(OUT,index=False,float_format='%.17g')

def check():
    r=pd.read_csv(OUT,float_precision='round_trip')
    assert len(r)==128 and not r.duplicated(['start','threshold']).any()
    assert r.groupby(['batch','threshold']).size().eq(16).all()
    assert sorted(r.batch.unique())==sorted(STARTS)
    assert (r.d3sq<=r.d4sq).all()
    assert r.groupby('start')[['ref0','ref1','ref2','d3sq','d4sq']].nunique().eq(1).all().all()
    for m,g in r.groupby('threshold'):
        hits=sum(len({x.id0,x.id1,x.id2}&{x.ref0,x.ref1,x.ref2}) for x in g.itertuples())
        excess=g[['sq0','sq1','sq2']].max(axis=1)-g.d3sq
        print(m, 'ID matches',hits,'/',len(g)*3, 'queries with d4 = d3',g.d4sq.eq(g.d3sq).sum(),
              'queries with a returned squared distance > d3 by more than 1% of d3',
              (excess>0.01*g.d3sq).sum())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    if p.parse_args().raw: run()
    check()

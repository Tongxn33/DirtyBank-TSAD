"""Validate V1 CSVs and stage lossless numeric caches in a private scratch directory."""
from pathlib import Path
import os, json, hashlib, io
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
base=Path(os.environ["DIRTYBANK_BASE"])
scratch=Path(os.environ["EXP_SCRATCH"])
out=Path(os.environ.get("EXP_ROOT",base))/"results"/"revision2"
out.mkdir(exist_ok=True,parents=True)
cache=scratch/"cache"
cache.mkdir(exist_ok=True,parents=True)
records={ (sp[0],r["file"]):r for sp,rs in json.loads((base/"data/CLEAN_MANIFEST.json").read_text())['splits'].items() if sp.endswith("_Eva") for r in rs }
def tab(name):
    return pd.read_csv(base/"results"/name)
def atomic(path,buf):
    tmp=path.with_name(path.name+"."+str(os.getpid())+".tmp")
    tmp.write_bytes(buf)
    tmp.replace(path)
def dump(path,x):
    atomic(path,json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
def load(rec):
    p=cache/rec['sha256']
    return (np.load(str(p)+'.X.npy',mmap_mode='c'),np.load(str(p)+'.y.npy',mmap_mode='c'))
def convert(rec):
    root=Path(os.environ["TSBAD_DATA_DIR"])
    p=root/rec["rel_path"]
    if not p.exists():p=root/p.parent.name/p.parent.name/p.name
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==rec['sha256'],rec['file']
    tmp=cache/rec['sha256']
    if not tmp.with_suffix('.y.npy').exists():
        data=pd.read_csv(io.BytesIO(b))
        x=data.iloc[:,:-1].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():x=pd.DataFrame(x).ffill().bfill().fillna(0.).to_numpy(dtype=np.float64)
        y=data.iloc[:,-1].to_numpy(dtype=np.int64)
        assert x.shape==(rec['length'],rec['channels']) and y.sum()==rec['full_anomaly_points']
        for name,a in [('X',x),('y',y)]:
            dest=tmp.with_suffix('.'+name+'.npy')
            t=tmp.with_suffix('.'+name+'.'+str(os.getpid())+'.npy')
            np.save(t,a)
            t.replace(dest)
    return rec['sha256']
def cohortA():
    return [(r.split,r.file) for r in tab('evidence/short_files.csv').itertuples() if r.matched]
def cohortB():
    return [(r.split[0],r.file) for r in tab('evidence/injection_cells.csv').drop_duplicates(['split','file']).itertuples()]
def keyid(k):
    return k[0]+'_'+Path(k[1]).stem
def starts(n):
    return np.linspace(0,n-96,min(n-95,2048),dtype=np.int64)
def affected(y):
    c=np.r_[0,y.cumsum(dtype=np.int64)]
    return c[96:]>c[:-96]
if __name__=='__main__':
    assert len(cohortA())==403 and len(cohortB())==213 and len(records)==530
    priority=set(cohortA())|set(cohortB())
    items=sorted(records,key=lambda k:(k not in priority,-records[k]['length']*records[k]['channels']))
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,d in enumerate(pool.map(convert,[records[k] for k in items])):
            if i%40==0:print(i,d[:8],flush=True)
    dump(out/'data_verified.json',{keyid(k):r["sha256"] for k,r in records.items()})
    print('All',len(records),'input files verified.')

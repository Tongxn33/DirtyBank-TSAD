"""Score all 14 archived point traces in a common process. Validate metric acceleration."""
from review_data import *
import ctypes,sys,time,fcntl,traceback
import numpy.ctypeslib as ctl
from concurrent.futures import ProcessPoolExecutor
lib=ctypes.CDLL(str(scratch/'libreview_vus.so'))
lib.vus_pr.argtypes=[ctypes.c_int,ctypes.c_int,ctl.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'),ctl.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')]
lib.vus_pr.restype=ctypes.c_double
store=out/'A_metrics';store.mkdir(exist_ok=True)
locks=scratch/'A_metrics';locks.mkdir(exist_ok=True)
def metrics(v,x,period):
    assert np.isfinite(x).all() and v.shape==x.shape
    idx=np.argsort(-x)
    sv=-x[idx]
    at=np.flatnonzero(v[idx])
    end=np.searchsorted(sv,sv[at],side='right')
    tp=np.searchsorted(at,end,side='left')
    ap=float((tp/end).mean())
    thresh=sv[np.linspace(0,len(x)-1,250).astype(int)]
    rank=np.searchsorted(thresh,-x,side='left').astype(np.int32)
    assert rank.max()<=249
    if v.mean()>.99:
        import tsbad_eval as te
        pr=te.evaluate_score_official_tsbad(v,x,period)['VUS_PR']
    else:pr=lib.vus_pr(len(v),period,rank,np.ascontiguousarray(v,dtype=np.int32))
    assert pr>=-1e-9 and pr<=1.0000001
    return dict(AP=ap,VUS_PR=pr)
def read(p):
    cfg=json.loads(p.read_text())
    k=(cfg['split'],cfg['file']);a,b=cfg['suffix']
    v=load(records[k])[1][a:b]
    f=scratch/'points'/(p.stem+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['point_sha256']
    return v,max(1,cfg['period']),f
def evaluate(p):
    with (locks/p.name).open('a') as lk:
        try:fcntl.flock(lk.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if (store/p.name).exists():return
        v,w,f=read(p)
        with np.load(f) as z:
            m={h:metrics(v,z[h],w) for h in z.files}
        assert len(m)==14
        dump(store/p.name,m)
def test():
    import tsbad_eval as te
    errors=[]
    rng=np.random.default_rng(8111)
    for n in [320,960,1600,10000]:
        for j in range(2):
            v=(rng.random(n)<(.01 if j else .06)).astype('int64')
            x=np.round(rng.normal(size=n),j+1)
            w=45 if n<2000 else 19
            a=te.evaluate_score_official_tsbad(v,x,w)
            b=metrics(v,x,w)
            errors.append([abs(a[k]-b[k]) for k in b])
    for t in ['R1','R2','R3']:
        files=sorted((out/'A_runs').glob('A_'+t+'*.json'))
        for p in files[::max(1,len(files)//4)][:4]:
            v,w,f=read(p)
            with np.load(f) as z:x=z['dirty']
            a=te.evaluate_score_official_tsbad(v,x,w)
            b=metrics(v,x,w)
            errors.append([abs(a[k]-b[k]) for k in b])
            print(p.stem,w,errors[-1],flush=True)
    e=np.max(errors,axis=0)
    print('checked',len(errors),'max abs',e,flush=True)
    assert e.max()<1e-12
    dump(out/'metric_validation.json',dict(cases=len(errors),max_AP=e[0],max_VUS_PR=e[1]))
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:
        with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
            while True:
                tasks=[p for p in (out/'A_runs').glob('*.json') if not (store/p.name).exists()]
                print('queue',len(tasks),'finished',len(list(store.glob('*.json'))),flush=True)
                if tasks:list(pool.map(evaluate,tasks))
                if len(list(store.glob('*.json')))==2015 or 'once' in sys.argv:break
                time.sleep(20)

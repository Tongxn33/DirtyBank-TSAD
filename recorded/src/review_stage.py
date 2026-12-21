"""Freeze a single R1 fit and a single set of R2 clean embeddings per design unit."""
from review_data import *
from task2_b2_paano_complete import load_paano_encoder_cls, train_paano_native
from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows
import torch, time, sys, fcntl, traceback
import importlib.metadata as im
from contextlib import contextmanager
weights=scratch/'frozen'; weights.mkdir(exist_ok=True)
staging=out/'staging';staging.mkdir(exist_ok=True)
seeds=[2027,2028,2029]
device=torch.device('cuda:0')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<22),b''):h.update(part)
    return h.hexdigest()
def spec():
    return dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                numpy=np.__version__,pandas=pd.__version__,sklearn=im.version('scikit-learn'),
                python=sys.version.split()[0],tf32=torch.backends.cuda.matmul.allow_tf32)
def unit(d,k):
    r=records[k]; tr=r['nominal_tr_index']
    raw,y=load(r)
    if d=='A':
        a=tr;b=tr+(len(y)-tr)//2; c=b
    else:
        a=0;b=tr;c=cut[k]
    return raw[a:b],y[a:b],raw[c:],y[c:],a,c
def oracle(y):
    cl=np.flatnonzero(~affected(y))
    assert len(cl)>=3
    return cl[np.linspace(0,len(cl)-1,min(2048,len(cl)),dtype=np.int64)]
def qids(n):
    idx=np.arange(0,n-95,16)
    return np.append(idx,n-96) if idx[-1]!=n-96 else idx
def ident(d,k,t,sd):
    return f'{d}_{t}_{sd}_'+keyid(k)
def modelpath(d,k,t,sd):
    return weights/(ident(d,k,t,sd)+('.pt' if t=='R1' else '.npz'))
@contextmanager
def lock(path):
    with path.open('a') as f:
        try: fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False;return
        yield True
def startmodel(t):
    if t=='R1':
        return load_paano_encoder_cls()
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(os.environ['CHRONOS2_DIR'],device_map=str(device),dtype=torch.bfloat16).model.eval()
def freeze(d,k,t,sd,model,versions):
    name=ident(d,k,t,sd)
    p=modelpath(d,k,t,sd)
    path=staging/(name+'.json')
    if p.exists() and path.exists():return False
    with lock(weights/(name+'.lock')) as ok:
        if not ok or (p.exists() and path.exists()):return False
        x,y,q,v,a,c=unit(d,k)
        st=time.time()
        tmp=p.with_suffix('.part')
        if t=='R1':
            net=train_paano_native(x,model,sd,device)
            torch.save({k:r.detach().cpu() for k,r in net.state_dict().items()},tmp)
        else:
            ri=starts(len(x)); u=np.union1d(ri,oracle(y)) if d=='A' else ri
            ze=encode_chronos2_windows(model,q,qids(len(q)),device)
            zr=encode_chronos2_windows(model,x,u,device)
            with tmp.open('wb') as f: np.savez(f,starts=u,bank=zr,queries=ze)
        tmp.replace(p)
        dump(path,dict(design=d,split=k[0],file=k[1],track=t,seed=sd,raw_digest=records[k]['sha256'],
                       checkpoint=sha(p),history=[a,a+len(y)],suffix=[c,c+len(v)],**versions))
        print(name,round(time.time()-st,2),flush=True)
        return True
cut={(r.split[0],r.file):r.eval_start for r in tab('evidence/injection_cells.csv').drop_duplicates(['split','file']).itertuples()}
def main():
    t=sys.argv[1]
    assert t in ['R1','R2']
    print('stage',t,spec(),flush=True)
    model=startmodel(t)
    vs=spec()
    if t=='R1':
        vs.update({f:sha(Path(os.environ['PAANO_SRC_DIR'])/f) for f in ['model.py','utils/utils.py']})
    else:
        vs.update({f:sha(Path(os.environ['CHRONOS2_DIR'])/f) for f in ['model.safetensors','config.json']})
        vs.update(chronos=im.version('chronos-forecasting'),transformers=im.version('transformers'))
    todo=[(d,k,sd) for d,ks in [('A',cohortA()),('B',cohortB())] for k in ks for sd in (seeds if t=='R1' else [2027])]
    todo.sort(key=lambda z:-records[z[1]]['channels']*records[z[1]]['length'])
    if os.environ.get("SMALL_FIRST")=="1":todo.reverse()
    n=0
    for d,k,sd in todo:
        if not (cache/(records[k]['sha256']+'.y.npy')).exists():continue
        if torch.cuda.mem_get_info()[0] < 2300*(1<<20):torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 2100*(1<<20):time.sleep(4);continue
        try:
            n+=freeze(d,k,t,sd,model,vs)
        except Exception as e:
            print('failure',ident(d,k,t,sd),str(e),flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
            if not n:raise
        if len(sys.argv)>2 and n>=int(sys.argv[2]):break
    print('completed in worker',n)
if __name__=='__main__':main()

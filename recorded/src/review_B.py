"""Independent paired 0, 5, 20% export. Preserve every draw and mask. No labels in retrieval."""
from review_A import *
from review_manifest import read_plan,encode,stable_file_hash
from task2_b2_paano_complete import splice_smooth
from review_graph import graph_encode
from functools import lru_cache
report=out/'B_runs';report.mkdir(exist_ok=True)
blocked=scratch/'B_locks';blocked.mkdir(exist_ok=True)
@lru_cache(maxsize=2)
def scales(sp):
    return json.loads((out/f'HB_prefix_{sp}.json').read_text())
@lru_cache(maxsize=48)
def rdata(k):return load(records[k])[0]
@lru_cache(maxsize=300)
def hsc(k):
    return [np.array(v,dtype=np.float64)[None,:] for v in scales(k[0])[k[1]]]
def build(k,x,draws,d):
    loc,sc=hsc(k)
    a=x.copy()
    y=np.zeros(len(x),dtype=np.int64)
    for z in draws:
        donor=(k[0],z['donor_file'])
        seg=rdata(donor)[z['event_start']:z['event_stop']]
        if d!='ES':
            l,s=hsc(donor)
            seg=loc+np.clip((seg-l)/s,-50,50)*sc
        idx=z['offset']+np.arange(z['stop']-z['start'])
        if z['tiled']:
            t=idx%(len(seg)*2);idx=np.minimum(t,len(seg)*2-1-t)
        splice_smooth(a,y,z['start'],loc+z['amplitude']*(seg[idx]-loc))
    return a,y
def controls(r,sd,fn):
    seed=sd*100003+stable_file_hash(fn)+8111
    raw=np.random.default_rng(seed).random((5,r))
    blocks=make_block_slices(r,8)
    def order(a):return np.argsort(np.argsort(a,axis=1),axis=1).astype(np.int32)
    return seed,order(raw),[(l,u,order(raw[:,l:u])) for l,u in blocks]
def match(mask,ctrl):
    _,glob,blocks=ctrl
    total=glob<int(mask.sum())
    chunks=[rank<int(mask[l:u].sum()) for l,u,rank in blocks]
    block=np.hstack(chunks)
    m=np.vstack([np.ones(len(mask),bool),mask[None,:],block,total])
    assert (m[1:].sum(1)==mask.sum()).all()
    for l,u,_ in blocks:assert (block[:,l:u].sum(1)==mask[l:u].sum()).all()
    return m
def point_ap(v,wp,pos):
    # Identical double-precision point aggregation to the V1 scorer.
    n=len(v)
    if pos is None:
        q=np.empty((len(wp),wp.shape[1]+1),dtype=np.float64);q[:,0]=0
        np.cumsum(wp,dtype=np.float64,axis=1,out=q[:,1:])
        idx=np.arange(n);lo=np.maximum(0,idx-95);hi=np.minimum(wp.shape[1],idx+1)
        p=(q[:,hi]-q[:,lo])/(hi-lo)[None,:]
    else:
        d=np.zeros((len(wp),n+1),dtype=np.float64)
        d[:,pos]=wp;d[:,pos+96]-=wp
        count=np.zeros(n+1);count[pos]=1;count[pos+96]-=1
        p=np.cumsum(d[:,:-1],axis=1)/np.cumsum(count[:-1])[None,:]
    assert np.isfinite(p).all()
    ans=[]
    positives=int(v.sum())
    assert positives>0
    for s in p:
        # Process ties as a group, including ties that contain positives.
        idx=np.argsort(-s);sv=s[idx];ys=v[idx]
        at=np.flatnonzero(ys)
        end=np.searchsorted(-sv,-sv[at],side='right')
        tp=np.searchsorted(at,end,side='left')
        ans.append(float((tp/end).mean()))
    return ans
def retrieval(z,r,mask):
    # The first 12 serve as a shortlist only. Missing neighbors fall back to
    # an exact search in the retained subbank for that query/mask.
    k=min(12,r.shape[1])
    v,j=r.topk(k,largest=False,dim=1)
    hit=mask[:,j]
    vals=v[None].expand(len(mask),-1,-1).masked_fill(~hit,float('inf'))
    best=vals.topk(3,dim=2,largest=False).values.mean(2)
    missing=torch.nonzero(best.isinf(),as_tuple=True)
    if len(missing[0]):
        for offset in range(0,len(missing[0]),2048):
            i,b=[p[offset:offset+2048] for p in missing]
            d=r.index_select(0,b).masked_fill(~mask.index_select(0,i),float('inf'))
            best[i,b]=d.topk(3,largest=False,dim=1).values.mean(1)
    return best
@torch.inference_mode()
def score(k,t,sd,model):
    x,y,q,v,a,c=unit('B',k)
    plan=read_plan(k)
    s=np.array(plan['starts']);r=len(s);assert np.array_equal(s,starts(len(x))) and c==plan['cut']
    selectors=controls(r,sd,k[1])
    pos=qids(len(q)) if t=='R2' else None
    fit=ident('B',k,t,sd if t=='R1' else 2027)
    if t=='R1':
        net=get_r1(model,k,'B',sd)
        qe=tensor(encode_windows(net,q,None,device))
    if t=='R2':
        with np.load(modelpath('B',k,t,2027)) as z:
            assert np.array_equal(s,z['starts'])
            clean=z['bank'];qe=tensor(z['queries'])
    if t=='R3':
        qdev=torch.from_numpy(np.ascontiguousarray(q)).to(device)
    n=len(q)-95 if pos is None else len(pos)
    rows=[]
    def one(xd,m,d,rate,morph,meta):
        pt={'arm':d,'rate':rate,'morph':morph,'bank_n':int(m.sum()),'history_sha256':hashlib.sha256(np.ascontiguousarray(xd)).hexdigest()}
        if t=='R1':
            qr=tensor(encode_windows(net,xd,s,device))
        if t=='R2':
            zr=clean.copy()
            if m.any():zr[m]=graph_encode(model,xd,s[m],device)
            qr=tensor(zr)
        if t=='R3':
            loc,sc=fit_scaler(xd,'HighBreakdown')
            h=np.clip((xd-loc)/sc,-1e6,1e6).astype(np.float32)
            qr=tensor(flatten_windows_at(h,s))
            stdq=(qdev-torch.from_numpy(loc).to(device))/torch.from_numpy(sc).to(device)
            view=stdq.clamp_(-1e6,1e6).float().unfold(0,96,1)
            pt.update(loc=loc.ravel().tolist(),scale=sc.ravel().tolist())
        kernel='R1' if t=='R1' else 'R2'
        if d!='DS':
            rr=distances(kernel,qr,qr)
            keep=compute_macro_3b_keep_mask(rr,B=8,m=3,kappa=2.5,q_floor=.65,scale_mode='std')
            del rr
            sets=match(keep,selectors)
            arr=torch.from_numpy(sets).to(device)
            pt.update(kept=int(keep.sum()),by_block=[int(keep[l:u].sum()) for l,u,_ in selectors[2]],
                      affected_kept=int((m&keep).sum()),masks=[maskbits(g) for g in sets[1:]])
        else:sets=np.ones((1,r),bool)
        ws=torch.empty((len(sets),n),device=device,dtype=torch.float32)
        for j in range(0,n,2048):
            e=min(n,j+2048)
            if t=='R3':
                z=view[j:e].contiguous().view(e-j,-1).mul_(1./math.sqrt(qr.shape[1]))
            else:z=qe[j:e]
            dj=distances(kernel,z,qr)
            if d=='DS':ws[0,j:e]=dj.topk(3,largest=False,dim=1).values.mean(1)
            else:ws[:,j:e]=retrieval(z,dj,arr)
        wp=ws.cpu().numpy()
        ap=point_ap(v,wp,pos)
        pt.update(ap=ap,window_sha256=hashlib.sha256(wp).hexdigest())
        rows.append(pt)
    one(x,np.zeros(r,dtype=bool),'clean',0,'M0',None)
    for row in plan['rows']:
        if row['seed']!=sd or row['rate'] not in [5,20]:continue
        for d,draws in row['arms'].items():
            xd,yh=build(k,x,draws,d)
            dirty=affected(yh)[s]
            assert int(yh.sum())==row['point_n'] and int(dirty.sum())==row['bank_n']
            if d=='DS' and not any(z['replaced'] for z in draws):
                prior=rows[-1];assert prior['arm']=='CS'
                assert prior['history_sha256']==hashlib.sha256(np.ascontiguousarray(xd)).hexdigest()
                rows.append(dict(arm=d,rate=row['rate'],morph=row['morph'],bank_n=row['bank_n'],
                            history_sha256=prior['history_sha256'],ap=prior['ap'][:1],reuse='CS'))
            else:one(xd,dirty,d,row['rate'],row['morph'],row)
    assert len(rows)==16
    obj=dict(file=k[1],split=k[0],source=records[k]['source_group'],track=t,seed=sd,history=[a,a+len(x)],
         suffix=[c,c+len(v)],stride=16 if t=='R2' else 1,fit_id=fit if t!='R3' else None,
         manifest=keyid(k)+'.json.gz',ctrl_seed=selectors[0],block8=make_block_slices(r,8),rows=rows,
         fields=['Dirty','std']+[f'block{i}' for i in range(5)]+[f'total{i}' for i in range(5)],
         batch=2048,metric='chord' if t=='R1' else 'Euclidean/GEMM',scaler='HB refit +/-1e6' if t=='R3' else 'internal',**spec())
    atomic(report/(ident('B',k,t,sd)+'.json.gz'),encode(obj))
_models={}
def worker_model(t):
    if t=='R3':return None
    if t not in _models:_models[t]=startmodel(t)
    return _models[t]
def main():
    tracks=sys.argv[1].split(',')
    ks=cohortB()
    ks.sort(key=lambda k:-records[k]['channels']*records[k]['length'])
    if os.environ.get("SMALL_FIRST")=="1":ks.reverse()
    print(spec(),flush=True)
    done=0
    for t in tracks:
        model=worker_model(t)
        for k in ks:
            for sd in seeds:
                name=ident('B',k,t,sd)
                if (report/(name+'.json.gz')).exists():continue
                if t!='R3' and not (staging/(ident('B',k,t,sd if t=='R1' else 2027)+'.json')).exists():continue
                with lock(blocked/(name+'.lock')) as ok:
                    if not ok or (report/(name+'.json.gz')).exists():continue
                    need=2700 if t!='R2' else 2850+records[k]['channels']*32
                    if torch.cuda.mem_get_info()[0]<need*(1<<20):torch.cuda.empty_cache()
                    if torch.cuda.mem_get_info()[0]<need*(1<<20):continue
                    st=time.time()
                    try:score(k,t,sd,model)
                    except Exception as e:
                        traceback.print_exc()
                        if isinstance(e,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache();continue
                        raise
                    done+=1
                    print(name,round(time.time()-st,3),flush=True)
                    if len(sys.argv)>2 and done>=int(sys.argv[2]):return
    print('completed in worker',done)
if __name__=='__main__':main()

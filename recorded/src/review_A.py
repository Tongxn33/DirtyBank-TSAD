"""Single-export Protocol A, fixed candidate set; save full point scores on scratch for offline metrics."""
from review_stage import *
from macro_defenses import (compute_lof_from_dist_matrix,compute_macro_3b_keep_mask,
        compute_norma_features,gpu_event_knn_chunk,make_block_slices,rank_norm)
from tsbad_eval import distribute_patch_scores_to_points as dense,distribute_strided_scores_to_points as sparse, find_length_rank_official
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at
from task2_b2_paano_complete import encode_windows
import math, gc
points=scratch/'points';points.mkdir(exist_ok=True)
info=out/'A_runs';info.mkdir(exist_ok=True)
def tensor(z):
    return torch.from_numpy(np.asarray(z)).to(device=device,dtype=torch.float32)
def maskbits(a):
    return np.packbits(a).tobytes().hex()
def distances(t,x,y):
    if t=='R1':
        return torch.sqrt(torch.clamp(2.0*(1.0-(x@y.T).clamp(max=1.)),min=0.0))
    mm='use_mm_for_euclid_dist_if_necessary' if t=='R2' else 'donot_use_mm_for_euclid_dist'
    return torch.cdist(x,y,compute_mode=mm)
def get_r1(model,k,d,seed):
    net=model(in_channels=records[k]['channels'],use_revin=True)
    net.load_state_dict(torch.load(modelpath(d,k,'R1',seed),map_location="cpu",weights_only=True))
    return net.to(device).eval()
@torch.inference_mode()
def score(k,t,sd,model):
    name=ident('A',k,t,sd)
    x,y,q,v,a,c=unit('A',k)
    s=starts(len(y)); clean=oracle(y); r=len(s)
    m=affected(y)[s]; nbad=int(m.sum())
    pos=qids(len(q)) if t=='R2' else None
    per=int(find_length_rank_official(q[:,0]))
    stride=16 if t=='R2' else 1
    batch=2048
    same=np.array_equal(clean,s)
    if t=='R1':
        net=get_r1(model,k,'A',sd)
        # One encoding per distinct historical start, shared by both banks.
        u=np.union1d(s,clean)
        e=encode_windows(net,x,u,device).astype(np.float32)
        xr=e[np.searchsorted(u,s)]
        xc=e[np.searchsorted(u,clean)]
        qe=encode_windows(net,q,None,device).astype(np.float32)
        del net
    if t=='R2':
        with np.load(modelpath('A',k,t,sd)) as z:
            u=z['starts'];e=z['bank']
            assert np.array_equal(u,np.union1d(s,clean))
            xr=e[np.searchsorted(u,s)]
            xc=e[np.searchsorted(u,clean)] if not same else xr
            qe=z['queries']
            assert len(qe)==len(pos)
            del e
    if t=='R3':
        loc,sc=fit_scaler(x,'HighBreakdown')
        h=(x-loc)/sc
        xr=flatten_windows_at(h,s)
        xc=xr if same else flatten_windows_at(h,clean)
        # Stream raw windows. Do not create a dense N x C x W tensor for long inputs.
        view=np.lib.stride_tricks.sliding_window_view((q-loc)/sc,96,axis=0)
        batch=max(128,min(1024,32768//x.shape[1]))
    qr=tensor(xr);qc=qr if same else tensor(xc)
    ss=torch.tensor(s,dtype=torch.long,device=device)
    rr=distances(t,qr,qr)
    masks={h:compute_macro_3b_keep_mask(rr,B=8,m=3,kappa=2.5,q_floor=.65,scale_mode=h) for h in ('std','iqr')}
    selftrim=gpu_event_knn_chunk(rr,ss,192,3)[:,2].cpu().numpy()
    masks['trim']=selftrim<=np.quantile(selftrim,.9)
    lf=compute_lof_from_dist_matrix(rr.cpu().numpy().astype(np.float64),k=20,excl_mask=np.abs(s[:,None]-s)<96)
    masks['lof']=lf<=np.quantile(lf,.9)
    for key,mask in masks.items():
        if mask.sum()<5:masks[key]=np.ones(r,dtype=bool)
    lw=tensor(np.clip(lf[masks['lof']],1,5))
    idx={key:torch.tensor(np.flatnonzero(m),device=device) for key,m in masks.items()}
    del rr
    proj=None
    if t=='R3' and xr.shape[1]>512:
        gen=torch.Generator(device=device).manual_seed(sd)
        proj=torch.randn((xr.shape[1],128),generator=gen,device=device)/math.sqrt(128)
    n=len(qe) if t!='R3' else len(view)
    fields=['dirty','rank5','ok10','ok20','event3','event5','trim','lof','a','std','iqr','skip','oracle']
    ws=torch.empty((n,len(fields)),dtype=torch.float32,device=device)
    b10=make_block_slices(r,10);exact=min(r,nbad+3)
    ranks=[min(r-1,max(2 if p==.05 else 3,round(r*p))) for p in (.05,.1,.2)]
    ranks.extend([exact-2])
    if t=='R3':
        kmq=np.empty((n,128 if proj is not None else xr.shape[1]),dtype=np.float32)
    for i in range(0,n,batch):
        end=min(n,i+batch)
        if t=='R3':
            raw=np.ascontiguousarray(view[i:end],dtype=np.float32).reshape(end-i,-1)*(1./math.sqrt(xr.shape[1]))
            z=tensor(raw)
            kmq[i:end]=(z@proj).cpu().numpy() if proj is not None else raw
        else:z=tensor(qe[i:end])
        dist=distances(t,z,qr)
        sorted_d=torch.sort(dist,dim=1).values
        dirty=sorted_d[:,:3].mean(1)
        rranks=[sorted_d[:,j-1:j+2].mean(1) for j in ranks]
        del sorted_d
        ev=gpu_event_knn_chunk(dist,ss,192,5)
        a4=torch.stack([dist[:,l:b].amin(1) for l,b in b10],1).sort(1).values[:,3]
        keep={}
        for key,j in idx.items():
            pr=dist.index_select(1,j)
            if key=='lof':pr.mul_(lw[None,:])
            keep[key]=pr.topk(3,dim=1,largest=False).values.mean(1)
        cb=dirty if same else distances(t,z,qc).topk(3,dim=1,largest=False).values.mean(1)
        ws[i:end]=torch.stack([dirty,*rranks[:3],ev[:,:3].mean(1),ev[:,4],keep['trim'],keep['lof'],a4,keep['std'],keep['iqr'],rranks[3],cb],1)
    scores=dict(zip(fields,ws.T.contiguous().cpu().numpy()))
    kmr=(qr@proj).cpu().numpy() if proj is not None else xr
    scores['wkm']=compute_norma_features(kmr,s,len(y),kmq if t=='R3' else qe,seed=sd,n_clusters=20)
    def to_pt(vs):
        return dense(vs,96,len(q)) if pos is None else sparse(vs,pos,96,len(q))
    assert all(np.isfinite(vs).all() for vs in scores.values())
    pts={h:to_pt(w) for h,w in scores.items()}
    pts['rankmed']=np.median(np.stack([rank_norm(pts[h]) for h in ['dirty','rank5','ok10','ok20']]),axis=0)
    del pts['rank5']
    assert len(pts)==14
    dest=points/(name+'.npz')
    with dest.with_suffix('.part').open('wb') as f:np.savez(f,**pts)
    dest.with_suffix('.part').replace(dest)
    dump(info/(name+'.json'),dict(file=k[1],split=k[0],source=records[k]['source_group'],track=t,seed=sd,
        history=[a,a+len(x)],suffix=[c,c+len(v)],train_pos=int(y.sum()),stride=stride,reference=s.tolist(),oracle=clean.tolist(),
        dirty_n=nbad,keep={key:maskbits(m) for key,m in masks.items()},period=per,block8=make_block_slices(r,8),
        batch=batch,metric={'R1':'chord','R2':'GEMM','R3':'direct'}[t],scaler='HB uncapped' if t=='R3' else 'internal',
        fit_id=name if t!='R3' else None,point_sha256=sha(dest),**spec()))
_models={}
def worker_model(t):
    if t=='R3':return None
    if t not in _models:_models[t]=startmodel(t)
    return _models[t]
def main():
    tracks=sys.argv[1].split(',')
    model=worker_model('R1') if 'R1' in tracks else None
    ks=cohortA()
    ks.sort(key=lambda k:-records[k]['channels']*records[k]['length'])
    if os.environ.get("SMALL_FIRST")=="1":ks.reverse()
    print(spec(),flush=True)
    done=0
    for t in tracks:
        for k in ks:
            for sd in (seeds if t=='R1' else [2027]):
                name=ident('A',k,t,sd)
                if (info/(name+'.json')).exists():continue
                if t!='R3' and not (staging/(name+'.json')).exists():continue
                with lock(points/(name+'.lock')) as ok:
                    if not ok or (info/(name+'.json')).exists():continue
                    need=2400 if t!='R2' else 2500+int(records[k]['channels']*34)
                    if torch.cuda.mem_get_info()[0] < need*(1<<20):torch.cuda.empty_cache()
                    if torch.cuda.mem_get_info()[0] < need*(1<<20):continue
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

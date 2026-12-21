"""Complete the existing matched 20% run with all three temporal rules and naive replay.
Requires the two frozen model stages of the recorded run. No fits are performed.
"""
import sys,os,gzip,time,json,hashlib,traceback
from pathlib import Path
from review_B import *
from evidence_injections import Event, select
from m1_plan import events,group,plan,tasks,prev
store=Path(os.environ['DIRECTORY_PAIR'])
locks=Path(os.environ['WORK_M1'])/'pair_locks'
def naive(k,p,row):
    local=[Event(*a) for a in events[group(k)] if a[0]==k[1] and a[1]>=p['cut']]
    assert local
    slots=[(z['start'],z['stop']-z['start']) for z in row['arms']['ES']]
    return list(select(local,slots,row['ESseed']-1))
@torch.inference_mode()
def run(k,t,sd,model):
    p=plan(k);s=np.array(p['starts']);r=len(s)
    x,y,q,v,a,c=unit('B',k)
    assert c==p['cut'] and np.array_equal(s,starts(len(x)))
    prior=json.loads(gzip.decompress((prev/'B_runs'/(ident('B',k,t,sd)+'.json.gz')).read_bytes()))
    b10=make_block_slices(r,10)
    pos=qids(len(q)) if t=='R2' else None
    if t=='R1':
        net=get_r1(model,k,'B',sd)
        qe=tensor(encode_windows(net,q,None,device))
    elif t=='R2':
        with np.load(modelpath('B',k,t,2027)) as z:
            assert np.array_equal(s,z['starts'])
            clean=z['bank'];qe=tensor(z['queries'])
    else:qdev=torch.from_numpy(np.ascontiguousarray(q)).to(device)
    fit=prior['fit_id']
    if fit:
        fp=modelpath('B',k,t,sd if t=='R1' else 2027)
        assert fp.stem==fit
        expected=json.loads((prev/'staging'/(fit+'.json')).read_text())['checkpoint']
        assert sha(fp)==expected,(k,sd)
    n=len(v)-95 if pos is None else len(pos)
    kernel='R1' if t=='R1' else 'R2'
    runs=[]
    def one(arm,morph,draws):
        if arm=='clean':hd=x;changed=np.zeros(r,dtype=bool)
        else:
            hd,inj=build(k,x,draws,'CS' if arm=='CS' else 'ES')
            changed=affected(inj)[s]
        row=dict(arm=arm,morph=morph,draws=draws,bank_n=int(changed.sum()),
                 history_sha256=hashlib.sha256(np.ascontiguousarray(hd)).hexdigest())
        if t=='R1':qr=tensor(encode_windows(net,hd,s,device))
        elif t=='R2':
            zr=clean.copy()
            if changed.any():zr[changed]=graph_encode(model,hd,s[changed],device)
            qr=tensor(zr)
        else:
            loc,sc=fit_scaler(hd,'HighBreakdown')
            row.update(loc=loc.ravel().tolist(),scale=sc.ravel().tolist())
            qr=tensor(flatten_windows_at(np.clip((hd-loc)/sc,-1e6,1e6).astype(np.float32),s))
            stdq=(qdev-torch.from_numpy(loc).to(device))/torch.from_numpy(sc).to(device)
            view=stdq.clamp_(-1e6,1e6).float().unfold(0,96,1)
        rr=distances(kernel,qr,qr)
        masks=[compute_macro_3b_keep_mask(rr,B=8,m=3,kappa=2.5,q_floor=.65,scale_mode=h) for h in ('std','iqr')]
        del rr
        row.update(masks=[maskbits(g) for g in masks],kept=[int(g.sum()) for g in masks])
        idx=[torch.as_tensor(np.flatnonzero(u),device=device) for u in masks]
        ws=torch.empty((4,n),device=device,dtype=torch.float32)
        for j in range(0,n,2048):
            e=min(n,j+2048)
            if t=='R3':z=view[j:e].contiguous().view(e-j,-1).mul(1./math.sqrt(qr.shape[1]))
            else:z=qe[j:e]
            d=distances(kernel,z,qr)
            ws[0,j:e]=d.topk(3,largest=False,dim=1).values.mean(1)
            ws[1,j:e]=torch.stack([d[:,l:b].amin(1) for l,b in b10],1).sort(1).values[:,3]
            for im,u in enumerate(idx):
                ws[2+im,j:e]=d.index_select(1,u).topk(3,largest=False,dim=1).values.mean(1)
        w=ws.cpu().numpy()
        row['window_sha256']=[hashlib.sha256(h.tobytes()).hexdigest() for h in w]
        row['ap']=point_ap(v,w,pos)
        if arm!='naive':
            pre=next(y for y in prior['rows'] if y['arm']==arm and y['morph']==morph and y['rate'] in (0,20))
            assert row['history_sha256']==pre['history_sha256'] and row['bank_n']==pre['bank_n']
            row['mismatch_std_mask']=row['masks'][0]!=pre['masks'][0]
            row['bridge_pp']=[100*(row['ap'][j]-pre['ap'][i]) for i,j in enumerate([0,2])]
        runs.append(row)
    one('clean','M0',[])
    for r0 in p['rows']:
        if r0['seed']==sd and r0['rate']==20:
            for arm in ('ES','CS','naive'):
                one(arm,r0['morph'],naive(k,p,r0) if arm=='naive' else r0['arms'][arm])
    assert len(runs)==10
    obj={f:prior[f] for f in ['file','split','source','seed','track','history','suffix','stride','fit_id','manifest','block8','batch','metric','scaler']}
    obj.update(block10=b10,fields=['Dirty','3a','std','iqr'],rows=runs,**spec())
    atomic(store/(ident('B',k,t,sd)+'.json.gz'),encode(obj))
    return max(abs(d) for h in runs for d in h.get('bridge_pp',[])),sum(u.get('mismatch_std_mask',0) for u in runs)
def main():
    jobs=tasks()
    locks.mkdir(parents=True,exist_ok=True);store.mkdir(parents=True,exist_ok=True)
    for t in sys.argv[1].split(','):
        assert t in ['R1','R2','R3']
        model=None
        for k,sd in jobs:
            name=ident('B',k,t,sd);f=store/(name+'.json.gz')
            if f.exists():continue
            with lock(locks/(name+'.lock')) as ok:
                if not ok or f.exists():continue
                need=3200 if t!='R2' else 3100+records[k]['channels']*32
                if torch.cuda.mem_get_info()[0]<need*2**20:torch.cuda.empty_cache()
                if torch.cuda.mem_get_info()[0]<need*2**20:continue
                start=time.monotonic()
                if t!='R3' and model is None:model=startmodel(t)
                try:result=run(k,t,sd,model)
                except torch.cuda.OutOfMemoryError:
                    traceback.print_exc()
                    torch.cuda.empty_cache();continue
                print(name,round(time.monotonic()-start,3),*result,flush=True)
                if 'one' in sys.argv:return
        del model;torch.cuda.empty_cache()
if __name__=='__main__': main()

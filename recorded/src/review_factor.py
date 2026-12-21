"""R3 at 20%. Cross scale fitting with distance path on the same recorded histories.
Only rescore uncapped inputs when reference rows or query values would change.
"""
from review_B import *
import gzip
folder=out/'R3_factor_runs';folder.mkdir(exist_ok=True)
locks=scratch/'factor_locks';locks.mkdir(exist_ok=True)
def rule(k,sd,mode):
    name=ident('B',k,'R3',sd)
    mpath=out/'B_singleton_manifest'/(keyid(k)+'.json.gz')
    alt=(mode=='singleton' and mpath.is_file())
    src=out/('B_singleton_runs' if alt else 'B_runs')/(name+'.json.gz')
    return name, (json.loads(gzip.decompress(mpath.read_bytes())) if alt else read_plan(k)),json.loads(gzip.decompress(src.read_bytes()))
@torch.inference_mode()
def run(k,sd,mode):
    name,plan,cfg=rule(k,sd,mode)
    x,y,q,v,a,c=unit('B',k);s=np.array(plan['starts'])
    assert cfg['suffix']==[c,c+len(v)] and np.array_equal(s,starts(len(x)))
    n=len(v)-95
    qdev=torch.from_numpy(np.ascontiguousarray(q)).to(device)
    values=[]
    for row in plan['rows']:
        if row['seed']!=sd or row['rate']!=20:continue
        for arm in ['ES','CS']:
            m=row['morph']
            z=next(t for t in cfg['rows'] if t['arm']==arm and t['rate']==20 and t['morph']==m)
            xd,_=build(k,x,row['arms'][arm],arm)
            assert hashlib.sha256(np.ascontiguousarray(xd)).hexdigest()==z['history_sha256']
            b=dict(arm=arm,morph=m,history_sha256=z['history_sha256'])
            for style in ['fixed','refit']:
                loc,sc=hsc(k) if style=='fixed' else [np.array(z[h])[None,:] for h in ('loc','scale')]
                h=(xd-loc)/sc
                qp=(qdev-torch.from_numpy(loc).to(device))/torch.from_numpy(sc).to(device)
                qcap=int((qp.abs()>1e6).sum().item())
                hcap=(np.abs(h)>1e6).any(axis=1)
                hcount=int(affected(hcap)[s].sum())
                b[style+'_query_values']=qcap;b[style+'_bank_rows']=hcount
                for cap in [True,False]:
                    pre=style+('_cap' if cap else '_uncap')
                    if not cap and not(qcap or hcount):
                        for kern in ('mm','direct'):b[pre+'_'+kern]=b[style+'_cap_'+kern]
                        continue
                    ref=tensor(flatten_windows_at(np.clip(h,-1e6,1e6) if cap else h,s))
                    view=(qp.clamp(-1e6,1e6) if cap else qp).float().unfold(0,96,1)
                    mm=not (cap and style=='refit')
                    both=torch.empty((1+int(mm),n),dtype=torch.float32,device=device)
                    for u in range(0,n,2048):
                        end=min(n,u+2048)
                        query=view[u:end].contiguous().view(end-u,-1).mul_(1./math.sqrt(ref.shape[1]))
                        for ii,kernel in enumerate(['R3','R2'] if mm else ['R3']):
                            both[ii,u:end]=distances(kernel,query,ref).topk(3,largest=False,dim=1).values.mean(1)
                    val=point_ap(v,both.cpu().numpy(),None)
                    b[pre+'_direct']=val[0];b[pre+'_mm']=val[1] if mm else z['ap'][0]
            values.append(b)
    assert len(values)==6
    dump(folder/(name+'.json'),dict(track='R3',rule=mode,split=k[0],file=k[1],seed=sd,source=cfg['source'],rows=values,
                               batch=2048,cap=1e6,**spec()))
def main():
    ks=cohortB()
    ks.sort(key=lambda k:-records[k]['channels']*records[k]['length'])
    if os.environ.get('SMALL_FIRST')=='1':ks.reverse()
    while True:
        waiting=0
        for k in ks:
            for sd in seeds:
                name=ident('B',k,'R3',sd)
                p=folder/(name+'.json')
                if p.exists():continue
                waiting+=1
                with lock(locks/(name+'.lock')) as ready:
                    if not ready or p.exists():continue
                    if torch.cuda.mem_get_info()[0]<2750*(1<<20):torch.cuda.empty_cache()
                    if torch.cuda.mem_get_info()[0]<2750*(1<<20):continue
                    start=time.time()
                    run(k,sd,'singleton')
                    print(name,round(time.time()-start,2),flush=True)
        if not waiting:break
        torch.cuda.empty_cache();time.sleep(24)
if __name__=='__main__':main()

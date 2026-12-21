"""Diagnose V1 CS donor-pool sensitivity. No archived scores used in constructing a pool."""
from review_B import *
from stage4_exp_A1_leakage_isolation import inject_with_locked_schedule
from review_manifest import Event,select
from collections import Counter
import gzip
def run():
    old=tab('stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv')
    old=old[(old.backbone=='r3_raw')&(old.source_group=='Exathlon')&old.donor_mode.str.startswith('Cross')]
    fi=tab("evidence/injection_files.csv")
    ev=tab('evidence/injection_events.csv')
    singles={r.file for r in fi.itertuples() if r.eligible and r.target_status!='repeated_target_digest'}
    targets=sorted([k for k in cohortB() if records[k]['source_group']=='Exathlon'],key=lambda k:(not k[1].startswith('828_'),k[0]!='U',k[1]))
    groups=dict()
    for sp in ['U','M']:
        items=[r.file for r in fi.itertuples() if r.eligible and r.split[0]==sp and 'Exathlon' in r.file]
        def d(f):return records[sp,f]['sha256']
        byhash={}
        for r in ev[(ev.split.str[0]==sp)&ev.file.str.contains('Exathlon')].itertuples():
            byhash.setdefault(d(r.file),[]).append((r.start,r.stop))
        groups[sp]=items,byhash
    results=[]
    for k in targets:
        items,byhash=groups[k[0]]
        def d(f):return records[k[0],f]['sha256']
        dedup=list(dict.fromkeys(d(f) for f in items))
        reps=[next(f for f in items if d(f)==h) for h in dedup]
        valid=[f for f in items if d(f)!=d(k[1])]
        sets={'manifest':reps,'singletons':[f for f in items if f in singles],'all':items,
              'by_length':sorted(reps,key=lambda f:-records[k[0],f]['length'])}
        canonical={d(f):f for f in reps}
        pools={key:[Event(canonical[d(f)],i,j) for f in files if f in valid for i,j in byhash[d(f)]] for key,files in sets.items()}
        if k[0]=='M' and 'all' not in sys.argv:continue
        x,y,q,v,_,_=unit('B',k)
        s=starts(len(x));n=len(v)-95;evpos=np.arange(n)
        a=read_plan(k)
        for row in a['rows']:
            if row['rate']!=20:continue
            m=row['morph'];sd=row['seed']
            ref=old[old.morph.str.startswith(m)&(old.file==k[1])&(old.seed==sd)].iloc[0]
            slots=[(z['start'],z['stop']-z['start']) for z in row['arms']['CS']]
            baseline=dict(file=k[1],split=k[0],seed=sd,morph=m,old=ref.dirty20_AP)
            memo={}
            for key,pool in pools.items():
                if not pool:continue
                ids=list(select(pool,slots,row['CSseed']))
                if key=='manifest':assert ids==row['arms']['CS']
                xd,yh=build(k,x,ids,'CS')
                h=hashlib.sha256(np.ascontiguousarray(xd)).hexdigest()
                if h not in memo:
                    loc,sc=fit_scaler(xd,'HighBreakdown')
                    rs=tensor(flatten_windows_at(np.clip((xd-loc)/sc,-1e6,1e6).astype(np.float32),s))
                    b=np.clip((q-loc)/sc,-1e6,1e6).astype(np.float32)
                    z=[]
                    for j in range(0,n,2048):
                        dists=distances('R2',tensor(flatten_windows_at(b,evpos[j:j+2048])),rs)
                        z.append(dists.topk(3,dim=1,largest=False).values.mean(1))
                    memo[h]=100*point_ap(v,torch.cat(z).cpu().numpy()[None,:],None)[0]
                baseline[key]=memo[h]
            results.append(baseline)
            if k==targets[0]:print([sd,m,*[round(x,5) for x in list(baseline.values())[4:]]],flush=True)
        print(k[1],{label:sum(abs(r[label]-r['old'])<1e-8 for r in results[-9:]) for label in pools if label in results[-1]},flush=True)
        pd.DataFrame(results).to_csv(out/'CS_pool_diagnostic.csv',index=False)
if __name__=='__main__':run()

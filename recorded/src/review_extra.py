"""Sensitivity to excluding peer files that belong to duplicate groups, where alternatives exist.
Only ten U files have a choice between multiple peer digests with this restriction.
"""
from review_B import *
import review_B as bmod
from review_manifest import strictdraws,select,Event,allowed
from collections import Counter
import gzip
other=out/'B_singleton_manifest';other.mkdir(exist_ok=True)
extra=out/'B_singleton_runs';extra.mkdir(exist_ok=True)
def read_single(k):
    return json.loads(gzip.decompress((other/(keyid(k)+'.json.gz')).read_bytes()))
def generate():
    events=tab('evidence/injection_events.csv')
    n=0
    rows=[]
    for sp in ['U','M']:
        counts=Counter(v['sha256'] for k,v in records.items() if k[0]==sp)
        local={k[1]:cut[k] for k in cohortB() if k[0]==sp}
        pool=[Event(z.file,z.start,z.stop) for z in events.itertuples() if z.split[0]==sp]
        for fn in local:
            k=sp,fn
            rec=records[k]
            orig=read_plan(k)
            def match_event(e):
                peer=records[sp,e.file]
                return all(rec[c]==peer[c] for c in ['source_group','channels']) and peer['sha256']!=rec['sha256']
            peers=[e for e in pool if match_event(e)]
            singles=[e for e in peers if counts[records[sp,e.file]['sha256']]==1]
            assert len(peers)==orig['cs_pool']
            rows.append(dict(split=sp,file=fn,source=rec['source_group'],standard=len(peers),singleton=len(singles),
                             fallback=not singles,changed=bool(singles and len(singles)<len(peers))))
            if not singles or peers==singles:continue
            assert rec['source_group']=='Exathlon' and sp=='U'
            n+=1
            orig['cs_pool']=len(singles)
            orig['strict_pool']=sum(allowed(e,local) for e in singles)
            orig['peer_rule']='singleton-first'
            for row in orig['rows']:
                slots=[(z['start'],z['stop']-z['start']) for z in row['arms']['CS']]
                wave=list(select(singles,slots,row['CSseed']))
                row['arms']['CS']=wave
                if row['rate']==20:
                    row['arms']['DS']=strictdraws(singles,slots,wave,local,row['redraw_seed'])
            atomic(other/(keyid(k)+'.json.gz'),encode(orig))
    assert n==10
    pd.DataFrame(rows).to_csv(out/'B_alternate_pools.csv',index=False)
    print('changed',n,'no singleton',sum(z['fallback'] for z in rows),flush=True)
def run(t):
    keys=[k for k in cohortB() if (other/(keyid(k)+'.json.gz')).exists()]
    assert len(keys)==10
    bmod.report=extra
    bmod.read_plan=read_single
    model=bmod.worker_model(t)
    while True:
        remaining=0
        for k in keys:
            for sd in seeds:
                name=ident('B',k,t,sd)
                dst=extra/(name+'.json.gz')
                if dst.is_file():continue
                remaining+=1
                if t=='R1' and not (staging/(name+'.json')).exists():continue
                with lock(blocked/('alternate_'+name+'.lock')) as ok:
                    if not ok or dst.is_file():continue
                    st=time.time()
                    if torch.cuda.mem_get_info()[0]<2200*(1<<20):
                        torch.cuda.empty_cache()
                        if torch.cuda.mem_get_info()[0]<2200*(1<<20):continue
                    bmod.score(k,t,sd,model)
                    print(name,round(time.time()-st,2),flush=True)
        if not remaining:break
        time.sleep(15)
if __name__=='__main__':
    if sys.argv[1]=='init':generate()
    else:run(sys.argv[1])

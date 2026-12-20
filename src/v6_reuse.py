"""Exploratory matched-event replay for M3, 20% nominal, fixed clean HB."""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
import time

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score
from paths import CLEAN_MANIFEST, RESULTS_DIR, resolve_csv_path
from tsbad_eval import distribute_patch_scores_to_points
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at
from task2_b2_paano_complete import splice_smooth
from run_leakfree_protoB import load_series_csv
from macro_defenses import make_block_slices
import v6_reuse_kernel as kernel

OUT=RESULTS_DIR/'v6/reuse'
SEEDS=(2027,2028,2029)
W=96
META={}
PLAN={}
ARMS=('ES','CS','matched')
FORCE = False


def length(e):
    return e[2]-e[1]

def options(e,size):
    n=length(e)
    return 2*n if 1<n<size else max(1,n-size+1)

def event(row):
    return row['donor_file'],int(row['event_start']),int(row['event_stop'])

def trace_rows(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def records():
    """Plan matching and sampling from metadata alone."""
    META.clear()
    PLAN.clear()
    raw=RESULTS_DIR/'evidence'
    splits=json.loads(CLEAN_MANIFEST.read_text())['splits']
    for split in ('U_Eva','M_Eva'):
        for r in splits[split]:
            META[split,r['file']]=r
    catalog=defaultdict(list)
    for r in trace_rows(raw/'injection_events.csv'):
        split,f=r['split'],r['file']
        rec=META[split,f]
        catalog[split,rec['source_group'],rec['channels']].append((f,int(r['start']),int(r['stop'])))
    slots=defaultdict(list)
    for r in trace_rows(raw/'injection_slots.csv'):
        if r['morph'][:2]=='M3' and r['donor_mode'][0] in 'EC':
            slots[r['split'],r['file'],int(r['seed']),r['donor_mode'][0]].append(r)
    cells=trace_rows(raw/'injection_cells.csv')
    for r in cells:
        if r['morph'][:2]!='M3' or r['donor_mode'][0]!='C': continue
        sp,f,seed=r['split'],r['file'],int(r['seed'])
        rec=META[sp,f]
        h,cut,c=int(r['history_stop']),int(r['eval_start']),rec['channels']
        assert h==rec['nominal_tr_index']
        source=rec['source_group']
        es,cs=(slots[sp,f,seed,k] for k in ('E','C'))
        assert len(es)==len(cs)==16
        width=int(es[0]['stop'])-int(es[0]['start'])
        assert all(int(rr['stop'])-int(rr['start'])==width for rr in es+cs)
        assert all((a['start'],a['stop'])==(b['start'],b['stop']) for a,b in zip(es,cs))
        have=list(dict.fromkeys(event(x) for x in es))
        assert all(e[0]==f and e[2]<=cut for e in have)
        peers=[e for e in catalog[sp,source,c] if META[sp,e[0]]['sha256']!=rec['sha256']]
        peers=[e for e in peers if length(e)>=min(width,8)] or peers
        assert len(peers)==int(cs[0]['candidates'])
        q=rec['length']-cut
        # Approximate CPU load, in units of scalar point comparisons.
        budget=h*(q+min(h,2048))*(c+8)
        info=dict(split=sp[0],source=source,file=f,seed=seed,h=h,q=q,c=c,cost=budget,
                  es_distinct=len(have),cs_distinct=len(set(map(event,cs))),eligible=len(peers),
                  possible=int(len(peers)>=len(have)))
        arms={'ES':es,'CS':cs}
        if len(peers)>=len(have):
            # Minimize total absolute log-length error across the distinct events.
            # Permute peer columns to avoid a persistent manifest-order preference.
            rng=np.random.default_rng(int(r['waveform_seed'])+91001)
            order=rng.permutation(len(peers))
            cost=np.abs(np.log([length(e) for e in have])[:,None]-
                        np.log([length(peers[i]) for i in order])[None,:])
            ri,ci=linear_sum_assignment(cost)
            link={have[i]:peers[order[j]] for i,j in zip(ri,ci)}
            assert len(set(link.values()))==len(have)
            matched=[]
            for a,b in zip(es,cs):
                e=link[event(a)]
                # Retain the CS amplitude and center of its offset quantile.
                off=int((int(b['offset'])+.5)*options(e,width)/options(event(b),width))
                assert 0<=off<options(e,width)
                matched.append(dict(b,donor_file=e[0],event_start=e[1],event_stop=e[2],
                                    offset=off,tiled=int(length(e)<width)))
            arms['matched']=matched
        PLAN[sp,f,seed]=info,arms
    assert len(PLAN)==213*3
    groups=defaultdict(list)
    for (sp,f,seed),(info,arms) in PLAN.items():
        if seed!=2027: continue
        if all(PLAN[sp,f,z][0]['possible'] for z in SEEDS):
            groups[sp,info['source']].append((info['cost'],f))
    # Include the cheapest feasible target per source, and up to two more
    # if each is below 1.5e9 budget units. Never use labels or scores to rank.
    selection=set()
    for (sp,source),pairs in groups.items():
        for rank,(cost,f) in enumerate(sorted(pairs)[:3]):
            if rank==0 or cost<=1_500_000_000:
                selection.add((sp,f))
    for key,(info,arms) in PLAN.items():
        info['included']=int(key[:2] in selection)
    return sorted([key for key in PLAN if key[:2] in selection],key=lambda k:-PLAN[k][0]['cost'])

@lru_cache(maxsize=6)
def load(sp,name):
    r=META[sp,name]
    p=resolve_csv_path(r)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    x,y=load_series_csv(p)
    loc,sd=fit_scaler(x[:r['nominal_tr_index']],'HighBreakdown')
    return x,y,loc,sd

def replay(key, only=None):
    """Reconstruct the actual signal at every splice using recorded choices."""
    sp,f,seed=key
    info,arms=PLAN[key]
    x,y,mu,s=load(sp,f)
    h,q=info['h'],info['q']
    for arm,rows in arms.items():
        if only and arm != only:
            continue
        hist=x[:h].copy()
        mask=np.zeros(h,dtype=int)
        for rr in rows:
            g,t,u=event(rr)
            p,l=int(rr['start']),int(rr['stop'])-int(rr['start'])
            z,_,m,sd=load(sp,g)
            seg=z[t:u]
            if arm!='ES':
                seg=mu+np.clip((seg-m)/sd,-50,50)*s
            idx=int(rr['offset'])+np.arange(l)
            if len(seg)<l:
                phase=idx%(2*len(seg))
                idx=np.minimum(phase,2*len(seg)-1-phase)
            snippet=mu+float(rr['amplitude'])*(seg[idx]-mu)
            splice_smooth(hist,mask,p,snippet)
        yield arm,(hist-mu)/s,(x[-q:]-mu)/s,y[-q:],mask

def touched(mask):
    c=np.r_[0,np.cumsum(mask)]
    return c[W:]!=c[:-W]

def prune(d):
    """Eight-block Macro-3b-std using the same order statistic and thresholds."""
    blocks=make_block_slices(len(d),8)
    mins=np.stack([d[:,a:b].min(1) for a,b in blocks],axis=1)
    for i,(a,b) in enumerate(blocks):
        mins[a:b,i]=np.inf
    z=np.sort(mins,axis=1)[:,2].astype(float)
    med=np.median(z)
    cut=max(med+2.5*max(1.4826*np.median(np.abs(z-med)),.25*z.std(),1e-8),np.quantile(z,.65))
    keep=z<=cut
    assert keep.sum()>=5
    return keep

def work(key, only=None):
    sp,f,seed=key
    info,arms=PLAN[key]
    fn=OUT/'parts'/(META[sp,f]['sha256']+'_'+str(seed)+'.json')
    if only:
        fn=fn.with_suffix('.'+only+'.json')
    if fn.exists() and not FORCE:
        return json.loads(fn.read_text())
    out=dict(split=sp[0],source=info['source'],file=f,seed=seed)
    for arm,hist,q,y,mask in replay(key,only):
        ids=np.linspace(0,len(hist)-W,min(2048,len(hist)-W+1),dtype=np.int64)
        dirty=touched(mask)[ids]
        working = fn.with_suffix('.chunks') if only is not None else None
        if working:
            working.mkdir(exist_ok=True)
        def cached(label, evaluate):
            if working is None:
                return evaluate()
            path = working / (label + '.npy')
            if path.exists() and not FORCE:
                return np.load(path, allow_pickle=False)
            result = evaluate()
            tmp = path.with_suffix(f'.{os.getpid()}.npy')
            np.save(tmp, result, allow_pickle=False)
            tmp.replace(path)
            return result

        keep=cached('prune', lambda: prune(kernel.within(flatten_windows_at(hist,ids))))
        scale=1/np.sqrt(hist.shape[1]*W)
        a,b=(np.ascontiguousarray(z,dtype=np.float32) for z in (hist,q))
        a*=scale
        b*=scale
        parts=[]
        for start in range(0,len(b)-W+1,8192):
            def score_chunk():
                d = kernel.slide(a, ids, b[start:start+8192+W-1])
                return kernel.top3(d, dirty, keep)
            parts.append(cached(str(start), score_chunk))
        raw,std,hit=np.vstack(parts).astype(float).T
        assert len(raw)==len(y)-W+1
        def ap(sc):
            return 100*average_precision_score(y,distribute_patch_scores_to_points(sc,W,len(y)))
        out.update({arm+'_ap':ap(raw),arm+'_std':ap(std),
                    arm+'_hit':100*hit[touched(y)].mean(),arm+'_kept':int(keep.sum())})
    tmp=fn.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out,allow_nan=False))
    tmp.replace(fn)
    return out

def generate(jobs,workers):
    kernel.init()
    kernel.check()
    (OUT/'parts').mkdir(exist_ok=True,parents=True)
    t=time.time()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as ex:
        todo={}
        # Interleave small units with large files to bound memory pressure.
        workload = [item for pair in zip(jobs[:len(jobs)//2],
                                          jobs[len(jobs)//2:][::-1]) for item in pair]
        if len(jobs) % 2:
            workload.append(jobs[len(jobs)//2])
        for k in workload:
            sp,f,seed=k
            path=OUT/'parts'/(META[sp,f]['sha256']+'_'+str(seed)+'.json')
            if path.exists() and not FORCE:
                continue
            arms=ARMS if PLAN[k][0]['cost']>1_500_000_000 else (None,)
            for arm in arms:
                todo[ex.submit(work,k,arm)]=k
        for i,fut in enumerate(as_completed(todo),1):
            r=fut.result()
            print(f"{i}/{len(todo)} {r['source']} {r['file'][:4]} {r['seed']} {time.time()-t:.1f}s",flush=True)
    rows=[]
    for k in jobs:
        sp,f,seed=k
        path=OUT/'parts'/(META[sp,f]['sha256']+'_'+str(seed)+'.json')
        if PLAN[k][0]['cost']>1_500_000_000 and (FORCE or not path.exists()):
            row={}
            for arm in ARMS:
                row.update(json.loads(path.with_suffix('.'+arm+'.json').read_text()))
        else:
            row=json.loads(path.read_text())
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False,float_format='%.12f')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    FORCE=args.force
    jobs=records()
    print('Planned file-seeds',len(jobs),flush=True)
    if args.run:
        generate(jobs,args.workers)

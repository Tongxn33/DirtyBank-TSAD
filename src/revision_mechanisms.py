"""Paired placement, nearest-neighbor and mixed-spike diagnostics.

All selection uses the manifest, protocol membership, length and hash only.
Run --run placement/queries/spikes then --run summary. No checkpoint from a
different run is loaded. The side experiments target point AP, not VUS.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from paths import CLEAN_MANIFEST, RESULTS_DIR, resolve_csv_path
from tsbad_eval import distribute_patch_scores_to_points
from task2_b2_paano_complete import (WINDOW as W, stable_file_hash, inject_contamination,
    make_fault_snippet, splice_smooth, train_paano_native, encode_windows, load_paano_encoder_cls, MORPHS)
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at
from run_leakfree_protoB import get_event_spans, load_series_csv
from macro_defenses import make_block_slices

OUT = RESULTS_DIR / 'revision'
SEEDS = (2027, 2028, 2029)
BLOCKS = (2,4,6,8)


def records(sp, task):
    meta=json.loads(CLEAN_MANIFEST.read_text())['splits'][sp]
    folder=RESULTS_DIR/'leakfree_protoB_event_split/r3_raw/runs'/f'{sp}_seed2027'
    files={p.stem+'.csv' for p in folder.glob('*.json')}
    if task=='queries':
        from stage4_exp_A1_leakage_isolation import get_strict_intersection_records
        files={r['file'] for r in get_strict_intersection_records(sp)[0]}
    seen=set()
    for r in sorted(meta,key=lambda r:r['file']):
        if r['file'] in files and r['sha256'] not in seen:
            seen.add(r['sha256'])
            if task!='placement' or r['nominal_tr_index']>=12000:
                yield r


def split(r):
    t=r['nominal_tr_index']
    x,y=load_series_csv(resolve_csv_path(r))
    z=x[t:]
    events=get_event_spans(y[t:])
    mid=len(events)//2
    cut=(events[mid-1][1]+events[mid][0])//2
    assert y[:t].sum()==0 and len(np.unique(y[t+cut:]))==2
    return x[:t], z[cut:], y[t+cut:], [z[s:e] for s,e in events[:mid]]


def place(x,donors,seed):
    """Each segment affects exactly length+95 possible window starts.
    Pad segments with 95 undisturbed points on both sides of each block.
    Use the same segment content and chronological order at every coverage.
    """
    n=len(x)
    size=round(.10*n/16)
    rng=np.random.default_rng(seed)
    med=np.median(x,axis=0,keepdims=True)
    snippets=[make_fault_snippet(donors,size,med,rng) for _ in range(16)]
    bounds=np.linspace(0,n-W+1,9,dtype=int)
    # Nested circular selection of consecutive bins, randomized origin.
    origin=rng.integers(8)
    for k in BLOCKS:
        target=sorted((origin+np.arange(k))%8)
        out=x.copy()
        mask=np.zeros(n,dtype=int)
        for b,ids in zip(target,np.array_split(np.arange(16),k)):
            lo,hi=bounds[b:b+2]
            left,right=lo+W-1, hi-size
            assert right-left >= (len(ids)-1)*(size+W-1)
            for j,pos in zip(ids,np.linspace(left,right,len(ids),dtype=int)):
                splice_smooth(out,mask,pos,snippets[j])
        touched=window_mask(mask)
        assert mask.sum()==size*16 and touched.sum()==16*(size+W-1)
        assert sum(touched[a:b].any() for a,b in zip(bounds,bounds[1:]))==k
        yield str(k),out,mask,None


def window_mask(mask):
    c=np.r_[0,np.cumsum(mask)]
    return c[W:]!=c[:-W]


def mixed(x,donors,seed,m):
    """Preserve ordinary faults; spikes never overlap their point locations."""
    base,y=inject_contamination(x,donors,.1,MORPHS[m],np.random.default_rng(seed+(3+4*m)*97))
    med,s=fit_scaler(x,'HighBreakdown')
    rng=np.random.default_rng(seed+923+m)
    # Candidates every other sample, so no two are adjacent, including
    # in the denser condition. Use identical positions at the two amplitudes.
    candidates=np.flatnonzero((y==0)&(np.arange(len(x))%2==rng.integers(2)))
    ids=rng.permutation(candidates)
    signs=rng.choice([-1,1],size=(max(1,round(len(x)*.005)),1))
    for rate,amp in [(0,0),(.001,100),(.001,1000),(.005,1000)]:
        n=max(1,round(len(x)*rate)) if rate else 0
        z=base.copy()
        mask=np.zeros(len(x),int)
        mask[ids[:n]]=1
        z[ids[:n]]=med+signs[:n]*amp*s
        assert not (mask & y).any() and not (mask[1:] & mask[:-1]).any()
        yield f'{rate:.3f}_{amp}',z,y,mask


def queries(x,q,y,donors,seed,foreign):
    from stage4_exp_A1_leakage_isolation import sample_burst_schedule,inject_with_locked_schedule
    naive=[q[a:b] for a,b in get_event_spans(y)]
    for m,morph in enumerate(MORPHS):
        slots=sample_burst_schedule(len(x),.2,morph,np.random.default_rng(seed+97*m+11))
        for i,pool in enumerate([naive,donors,foreign]):
            z,mask=inject_with_locked_schedule(x,pool,slots,np.random.default_rng(seed+97*m+700+i))
            yield f'M{m+1}_'+('naive','ES','CS')[i],z,mask,None


def distance(a,b,encoded):
    if encoded:
        return (2*(1-(a@b.T).clamp(max=1.))).sqrt()
    return torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist')


def pruning(bank,encoded):
    d=distance(bank,bank,encoded)
    mn=torch.stack([d[:,a:b].amin(1) for a,b in make_block_slices(len(bank),8)],dim=1)
    for b,(i,j) in enumerate(make_block_slices(len(bank),8)):
        mn[i:j,b]=float('inf')
    s=mn.sort(dim=1).values[:,2].cpu().numpy().astype(float)
    med=np.median(s)
    mad=1.4826*np.median(abs(s-med))
    out={}
    for key,scale in [('std',.25*s.std()),('iqr',np.diff(np.percentile(s,[25,75]))[0]/1.349)]:
        threshold=max(med+2.5*max(mad,scale,1e-8),np.quantile(s,.65))
        keep=s<=threshold
        if keep.sum()<5:
            keep[:]=True
        out[key]=(threshold,keep)
    return out


def ap(y,sc):
    pts=distribute_patch_scores_to_points(sc,W,len(y))
    assert np.isfinite(pts).all()
    return 100*average_precision_score(y,pts)


def summarize_query(row,y,scores):
    counts=np.convolve(y.astype(int),np.ones(W,int),'valid')
    clean,dirty,s1,s2,hits=scores.T
    for key,mask in [('normal',counts==0),('any',counts>0),('edge',(counts>0)&(counts<W)),('full',counts==W)]:
        row[key+'_n']=int(mask.sum())
        if not mask.any():
            continue
        a,b=clean[mask].mean(),dirty[mask].mean()
        row[key+'_clean']=a
        row[key+'_dirty']=b
        row[key+'_hit']=100*hits[mask].mean()
        row[key+'_anyhit']=100*(hits[mask]>0).mean()
        row[key+'_compression']=100*(a-b)/a if a>0 else np.nan
        row[key+'_bounded']=100*np.mean((clean[mask]-dirty[mask])/np.maximum(clean[mask]+dirty[mask],1.e-12))
    row['clean_ap']=ap(y,clean)
    row['dirty_ap']=ap(y,dirty)
    row['ap_shift']=row['dirty_ap']-row['clean_ap']
    for k in ('bounded','hit','anyhit'):
        row['any_minus_normal_'+k]=row['any_'+k]-row.get('normal_'+k,np.nan)


def compare(x,q,y,conditions,task,model,dev):
    """Jointly score all conditions on the exact same query tensor.
    Reuse clean distances only at unchanged reference positions.
    """
    encoded=model is not None
    n=len(x)-W+1
    ids=np.linspace(0,n-1,min(2048,n),dtype=np.int64)
    loc,sc=fit_scaler(x,'HighBreakdown')
    def tensor(t):
        return torch.as_tensor(t,dtype=torch.float32,device=dev)
    def ref(z):
        if encoded:
            return tensor(encode_windows(model,z,ids,dev))
        return tensor(flatten_windows_at((z-loc)/sc,ids))
    clean=ref(x)
    if encoded:
        queries_gpu=tensor(encode_windows(model,q,None,dev))
    else:
        queries_gpu=tensor((q-loc)/sc).unfold(0,W,1)
    nq=len(q)-W+1
    qhits=window_mask(y)
    jobs=[]
    for label,z,mask,spike in conditions:
        dirty=window_mask(mask)[ids]
        bad=window_mask(spike)[ids] if spike is not None else np.zeros_like(dirty)
        union=dirty|bad
        keep=~union
        bank=ref(z)
        row=dict(cell=label,point_pct=100*mask.mean(),win_pct=100*window_mask(mask).mean(),
                 bank_pct=100*dirty.mean(),bank_blocks=sum(int(dirty[i:j].any()) for i,j in make_block_slices(len(ids),8)))
        pruned={}
        if task!='queries':
            for key,(thr,passed) in pruning(bank,encoded).items():
                row[key+'_threshold']=thr
                for kind,k in [('ordinary',dirty),('no_spike',dirty&~bad),('clean',keep)]:
                    row[key+'_'+kind+'_retained']=100*passed[k].mean() if k.any() else np.nan
                pruned[key]=torch.as_tensor(passed,device=dev)
        jobs.append((row,bank[union],torch.as_tensor(union,device=dev),pruned,[]))
    for start in range(0,nq,4096):
        query=queries_gpu[start:start+4096]
        if not encoded:
            query=query.reshape(len(query),-1)*(1/np.sqrt(q.shape[1]*W))
        d0=distance(query,clean,encoded)
        c=d0.topk(3,largest=False).values
        for row,bank,union,masks,parts in jobs:
            d=d0.clone()
            if len(bank):
                d[:,union]=distance(query,bank,encoded)
            vals,idx=d.topk(3,largest=False)
            if task=='queries':
                hit=union[idx].float().mean(1)
                parts.append(torch.stack([c.mean(1),vals.mean(1),c[:,2],vals[:,2],hit],dim=1))
            else:
                bmins=torch.stack([d[:,i:j].amin(1) for i,j in make_block_slices(len(ids),10)],dim=1)
                p3a=bmins.sort(1).values[:,3]
                p3b=[d.masked_fill(~v[None,:],torch.inf).topk(3,largest=False).values.mean(1) for v in masks.values()]
                support=torch.zeros_like(p3a)
                if task=='placement':
                    matched=d.masked_fill(~union[None,:],torch.inf)
                    support=sum((matched[:,i:j].amin(1)<c[:,2]).float() for i,j in make_block_slices(len(ids),8))
                parts.append(torch.stack([vals.mean(1),p3a,*p3b,support],dim=1))
    for row,_,_,_,parts in jobs:
        arr=torch.cat(parts).cpu().numpy().astype(float)
        if task=='queries':
            summarize_query(row,y,arr)
        else:
            for j,key in enumerate(['dirty','3a','std','iqr']):
                row[key+'_ap']=ap(y,arr[:,j])
                if j:
                    row[key+'_gain']=row[key+'_ap']-row['dirty_ap']
            if task=='placement':
                row['support']=arr[qhits,4].mean()
                row['support_ge4']=100*(arr[qhits,4]>=4).mean()
        yield row


def run(args):
    global torch
    import torch
    torch.set_num_threads(1)
    dev=torch.device(args.device)
    if dev.type=="cuda":
        torch.cuda.set_per_process_memory_fraction(.36,dev)
    out=OUT/f'mech_{args.run}'
    out.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    for sp in ['U_Eva','M_Eva']:
        recs=list(records(sp,args.run))
        if args.run=='queries':
            from stage4_exp_A1_leakage_isolation import build_dedup_donor_pool
            donors=build_dedup_donor_pool(sp,set())
        for j,r in enumerate(recs):
            if j%args.shards!=args.shard:
                continue
            target=out/(sp+'_'+r['sha256']+'.csv')
            if target.exists() and not args.force:
                continue
            import fcntl
            lock=open(target.with_suffix(".lock"),"w")
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if target.exists() and not args.force:
                lock.close()
                continue
            rows=[]
            x,q,y,es=split(r)
            foreign=[]
            if args.run=='queries':
                loc,sc=fit_scaler(x,'HighBreakdown')
                foreign=[loc+a*sc for _,sha,segs in donors[(r['source_group'],r['channels'])] if sha!=r['sha256'] for a in segs]
                assert foreign
            for sd in SEEDS if args.run!='spikes' else [2027]:
                seed=sd*100003+stable_file_hash(r['file'])
                for rep in (['R3','R1'] if args.run=='placement' else ['R3']):
                    model=None
                    if rep=='R1':
                        model=train_paano_native(x,load_paano_encoder_cls(),sd,dev)
                    for m in (range(2) if args.run=='spikes' else [None]):
                        if args.run=='placement':
                            conditions=place(x,es,seed)
                        elif args.run=='queries':
                            conditions=queries(x,q,y,es,seed,foreign)
                        else:
                            conditions=mixed(x,es,seed,m)
                        with torch.inference_mode():
                            for row in compare(x,q,y,conditions,args.run,model,dev):
                                rows.append(dict(split=sp[0],source=r['source_group'],file=r['file'],seed=sd,
                                                 track=rep,morph='M'+str(m+1) if m is not None else args.run,**row))
            assert len(rows)=={'queries':27,'placement':24,'spikes':8}[args.run]
            tmp=target.with_suffix('.tmp')
            pd.DataFrame(rows).to_csv(tmp,index=False,float_format='%.10g')
            tmp.replace(target)
            lock.close()
            print(args.run,sp,j+1,len(recs),r['file'],round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',choices=['placement','queries','spikes','summary'],required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    if args.run=='summary':
        from revision_mech_stats import summarize
        summarize()
    else:
        run(args)

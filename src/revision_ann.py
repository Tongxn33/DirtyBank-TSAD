"""Labeled FAISS accuracy replay and CPU-component timing on Table 7/8 inputs.

The original all-negative SWaT timing batch is not suitable for evaluating
AP. Use the first three disjoint two-class batches after the bank instead.
An unmodified MITDB batch is shared by PaAno and Chronos-2. Index parameters
are held fixed across workloads. --run builds from signals, using one visible
GPU for features and direct exhaustive L2. The default checks the frozen measurements.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from paths import RESULTS_DIR, CLEAN_MANIFEST, resolve_csv_path

OUT=RESULTS_DIR/'revision'
R,N,W=50000,10000,96
Q=N+W-1
INDICES=('DirectL2','FlatDefault','IVFFlat','HNSWFlat')


def configure_cpu():
    import faiss
    if hasattr(os,'sched_getaffinity'):
        # Select distinct physical cores where the host exposes SMT pairs.
        chosen={}
        for i in sorted(os.sched_getaffinity(0)):
            path=Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list')
            k=path.read_text().strip() if path.exists() else str(i)
            chosen.setdefault(k,i)
        ids=list(chosen.values())[:8]
        os.sched_setaffinity(0,ids)
    else:
        ids=list(range(8))
    faiss.omp_set_num_threads(len(ids))
    return ids


def prepare(work,tsfm_python,cpu_id,ann_only):
    import torch
    import stage4_exp_A2_systems_faiss as old
    from task3_r3_protoA_and_scalers import fit_scaler,flatten_windows_at
    from run_leakfree_protoB import load_series_csv
    old.OUT_DIR=work
    torch.set_num_threads(1)
    dev=torch.device('cuda:0')
    data=old.get_real_embeddings_mitdb_swat(dev,tsfm_python)
    z=torch.as_tensor(data['zr_t7'],device=dev)
    bankfile=work/'cpu.npz'
    np.savez(bankfile,**{k:data[k] for k in ['zr_t7','t7_ref_ids','t7_L_tr']},
             rr_mm=torch.cdist(z,z,compute_mode='use_mm_for_euclid_dist').cpu().numpy(),
             rr_direct=torch.cdist(z,z,compute_mode='donot_use_mm_for_euclid_dist').cpu().numpy())
    if not ann_only:
        subprocess.run([sys.executable,str(Path(__file__).with_name('revision_cpu.py')),
                    '--input',str(bankfile)]+([] if cpu_id is None else ['--cpu',str(cpu_id)]),check=True)
    torch.cuda.empty_cache()
    meta=json.loads(CLEAN_MANIFEST.read_text())['splits']
    def series(sp,prefix):
        r=next(r for r in meta[sp+'_Eva'] if r['file'].startswith(prefix))
        return load_series_csv(resolve_csv_path(r))
    raw,y=series('U','171_MITDB_id_2')
    for d in (64,768):
        a=350000
        yield 'MITDB',d,data['zr_d'+str(d)],[(a,raw[a:a+Q,0],y[a:a+Q],data['ze_d'+str(d)])]
    raw,y=series('M','172_SWaT_id_2')
    assert np.unique(y[300000:300000+Q]).size==1
    raw=raw[:,:30]
    loc,sc=fit_scaler(raw[:200000],'HighBreakdown')
    Z=np.clip((raw-loc)/sc,-1e6,1e6).astype('float32')
    batches=[]
    for a in range(250000,len(y)-Q+1,Q):
        if np.unique(y[a:a+Q]).size==2:
            batches.append((a,raw[a:a+Q,0],y[a:a+Q],flatten_windows_at(Z,np.arange(a,a+N))))
        if len(batches)==3:
            break
    assert len(batches)==3
    yield 'SWaT',2880,data['zr_d2880'],batches


def search(bank,batches,which):
    import faiss
    dim=bank.shape[1]
    if which=='DirectL2':
        # Exact exhaustive reference, independent of FAISS norm expansion.
        import torch
        answers=[]
        with torch.inference_mode():
            corpus=torch.as_tensor(bank,device='cuda:0')
            for a,x,y,q in batches:
                values=[]
                ids=[]
                for batch in torch.as_tensor(q,device='cuda:0').split(512):
                    dist=torch.cdist(batch,corpus,compute_mode='donot_use_mm_for_euclid_dist')
                    v,k=dist.topk(3,largest=False)
                    values.append(v.square().cpu().numpy())
                    ids.append(k.cpu().numpy())
                answers.append((np.concatenate(values),np.concatenate(ids)))
        return answers
    if which=='FlatDefault':
        index=faiss.IndexFlatL2(dim)
    elif which=='IVFFlat':
        index=faiss.IndexIVFFlat(faiss.IndexFlatL2(dim),dim,894,faiss.METRIC_L2)
        index.nprobe=32
        index.train(bank)
    elif which=='HNSWFlat':
        index=faiss.IndexHNSWFlat(dim,32)
        index.hnsw.efConstruction=64
        index.hnsw.efSearch=64
    index.add(bank)
    return [index.search(q,3) for a,x,y,q in batches]


def run(tsfm_python,cpu_id,ann_only):
    import faiss
    from tsbad_eval import (evaluate_score_official_tsbad,find_length_rank_official,
                           distribute_patch_scores_to_points)
    from threadpoolctl import threadpool_limits
    rows=[]
    OUT.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='revision_') as tmp:
        for src,d,bank,batches in prepare(Path(tmp),tsfm_python,cpu_id,ann_only):
            cpu=configure_cpu()
            assert bank.shape==(R,d) and np.isfinite(bank).all()
            for which in INDICES:
                print(src,d,which,len(batches),flush=True)
                with threadpool_limits(limits=len(cpu),user_api='blas'):
                    faiss.omp_set_num_threads(len(cpu))
                    assert faiss.omp_get_max_threads()==len(cpu)
                    assert len(os.sched_getaffinity(0))==len(cpu)
                    hits=search(bank,batches,which)
                if which=='DirectL2':
                    gold=hits
                if which=='FlatDefault':
                    flat=hits
                for (dist,ii),(gd,gi),(a,x,y,q) in zip(hits,gold,batches):
                    assert q.shape==(N,d) and len(y)==Q and 0<sum(y)<Q
                    assert ii.min()>=0 and ii.max()<R and np.isfinite(dist).all()
                    recall=100*(ii[:,:,None]==gi[:,None,:]).any(2).mean()
                    win=np.sqrt(np.maximum(dist,0)).mean(1)
                    pts=distribute_patch_scores_to_points(win,W,Q)
                    period=find_length_rank_official(x)
                    metrics=evaluate_score_official_tsbad(y,pts,period)
                    rflat=np.nan
                    if which!='DirectL2':
                        fi=next(val[1] for val,item in zip(flat,batches) if item[0]==a)
                        rflat=100*(ii[:,:,None]==fi[:,None,:]).any(2).mean()
                    rows.append(dict(source=src,D=d,R=R,n_queries=N,start=a,n_points=Q,n_pos=int(y.sum()),
                                period=period,index=which,recall3=recall,AP=100*metrics['AP'],
                                VUS_PR=100*metrics['VUS_PR'],recall3_vs_flat=rflat,
                                threads=len(cpu),faiss=faiss.__version__))
                    print(which,a,round(recall,3),round(metrics['AP']*100,3),flush=True)
                gc.collect()
    pd.DataFrame(rows).to_csv(OUT/'ann_runs.csv',index=False,float_format='%.10f')


def summarize():
    rows=pd.read_csv(OUT/'ann_runs.csv')
    assert len(rows)==20 and set(rows.D)=={64,768,2880}
    assert rows.R.eq(R).all() and rows.n_queries.eq(N).all() and rows.n_points.eq(Q).all()
    assert (rows.n_pos>0).all() and (rows.n_pos<Q).all()
    assert rows[['recall3','AP','VUS_PR']].apply(lambda col: col.between(0,100)).all().all()
    keys=['source','D','start']
    for _,g in rows.groupby(keys):
        assert set(g['index'])==set(INDICES) and len(g)==4 and g.n_pos.nunique()==1
    ref=rows[rows['index']=='DirectL2'].set_index(keys)
    assert ref.recall3.eq(100).all()
    assert rows.query('D==64 or D==768').start.eq(350000).all()
    assert len(ref)==5
    for k in ['AP','VUS_PR']:
        rows['delta_'+k]=rows[k]-rows.set_index(keys).index.map(ref[k]).to_numpy()
        flat=rows[rows['index']=='FlatDefault'].set_index(keys)
        rows['vs_flat_'+k]=rows[k]-rows.set_index(keys).index.map(flat[k]).to_numpy()
    rows.to_csv(OUT/'ann_deltas.csv',index=False,float_format='%.10g')
    table=rows.groupby(['source','D','index'],as_index=False).agg(
          batches=('start','size'),recall3=('recall3','mean'),AP=('AP','mean'),
          VUS_PR=('VUS_PR','mean'),delta_AP=('delta_AP','mean'),delta_VUS_PR=('delta_VUS_PR','mean'),
          recall3_vs_flat=('recall3_vs_flat','mean'),vs_flat_AP=('vs_flat_AP','mean'),
          vs_flat_VUS_PR=('vs_flat_VUS_PR','mean'),
          min_delta_AP=('delta_AP','min'),max_delta_AP=('delta_AP','max'))
    table.to_csv(OUT/'ann_summary.csv',index=False,float_format='%.10g')
    print(table.round(4).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--ann-only',action='store_true',help='Keep previously completed CPU component measurements')
    p.add_argument("--cpu",type=int,help="Optional core for the Table 7 single-thread control")
    p.add_argument('--tsfm-py',default=os.environ.get('TSFM_PYTHON_BIN',sys.executable))
    args=p.parse_args()
    if args.run:
        run(args.tsfm_py,args.cpu,args.ann_only)
    summarize()

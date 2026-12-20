#!/usr/bin/env python3
"""Paired CPU replay for the missing Prefix HB VUS-PR contrast in Table 9.

Use --score for the full 114-file RD experiment with raw data and upstream
TSB-AD. With no arguments the script checks and summarizes the saved scores.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import tempfile
import time
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
import pandas as pd
from paths import CLEAN_MANIFEST, REPO_ROOT, resolve_csv_path

W = 96
RES = REPO_ROOT / 'results'
DIR = RES / 'v6/extra'
OLD = RES / 'stage4_closure/exp_A4_ablations/a4_1_type_routed_scaler_M144.csv'

# Direct float32 squared differences on flattened windows. Four neighboring
# queries share a reference read. The three minima are updated in start order.
# The SIMD reduction order can differ from PyTorch CUDA.
KERNEL = r"""
#include <cmath>
#include <limits>
#include <algorithm>
extern "C" void score(const float* q, const float* bank, float* out, int nq,
                      int nr, int d, int nt) {
    constexpr int tile = 32;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int lo=0; lo<nq; lo+=tile) {
        float top[tile][3];
        int n = std::min(tile,nq-lo);
        for (int i=0;i<n;i++)
            top[i][0]=top[i][1]=top[i][2]=std::numeric_limits<float>::infinity();
        for (int j=0;j<nr;j++) {
            const float *r = bank+j*d;
            for (int a=0;a<n;a+=4) {
                const float *p0 = q+size_t(lo+a)*d;
                const float *p1 = a+1<n ? p0+d : p0;
                const float *p2 = a+2<n ? p1+d : p0;
                const float *p3 = a+3<n ? p2+d : p0;
                float w=0,x=0,y=0,z=0;
                #pragma omp simd reduction(+:w,x,y,z)
                for (int k=0;k<d;k++) {
                    float u0=p0[k]-r[k], u1=p1[k]-r[k], u2=p2[k]-r[k], u3=p3[k]-r[k];
                    w+=u0*u0; x+=u1*u1; y+=u2*u2; z+=u3*u3;
                }
                float dist[4]={w,x,y,z};
                for(int t=0;t<std::min(n-a,4);t++) {
                    float *b=top[a+t], v=dist[t];
                    if (v < b[2]) {
                        if (v < b[1]) {
                            b[2]=b[1]; b[1]=std::max(b[0],v); b[0]=std::min(b[0],v);
                        } else b[2]=v;
                    }
                }
            }
        }
        for (int i=0;i<n;i++) {
            float *h=top[i];
            out[lo+i]=(std::sqrt(h[0])+std::sqrt(h[1])+std::sqrt(h[2]))/3.f;
        }
    }
}
"""


def kernel(path):
    so = Path(path) / 'direct.so'
    subprocess.run(['g++','-x','c++','-std=c++17','-O3','-march=native',
                    *(['-mprefer-vector-width=512'] if platform.machine()=='x86_64' else []),
                    '-fopenmp','-fPIC','-shared','-',
                    '-o', str(so)], input=KERNEL.encode(), check=True)
    compute = ctypes.CDLL(str(so)).score
    ptr = np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    compute.argtypes = [ptr]*3+[ctypes.c_int]*4
    compute.restype = None
    def evaluate(q,b,threads):
        assert q.shape[1] == b.shape[1] and len(b) >= 3
        out = np.empty(len(q),dtype=np.float32)
        compute(q,b,out,len(q),len(b),q.shape[1],threads)
        return out
    rng = np.random.default_rng(2027)
    for n,d in [(97,96),(100,96*51),(33,96*248)]:
        a = rng.standard_normal((n,d),dtype=np.float32)
        b = a[:8].copy()
        b[2] = b[1]
        exact = np.linalg.norm(a[:,None,:].astype(float)-b[None,:,:],axis=-1)
        np.testing.assert_allclose(evaluate(a,b,2),np.sort(exact,axis=1)[:,:3].mean(1),
                                   atol=1e-6,rtol=1e-5)
    return evaluate


def read_rd():
    original = pd.read_csv(OLD).query('train_pos>0').copy()
    manifest = pd.DataFrame(json.loads(CLEAN_MANIFEST.read_text())['splits']['M_Eva'])
    idx = original[['file','source_group','train_pos','unsup_delta_sc_AP','unsup_orcb_same_AP']]
    rd = idx.merge(manifest,on=['file','source_group'],validate='1:1')
    assert len(rd)==114 and rd.source_group.nunique()==15
    return rd


def measure(rec,evaluate,threads):
    from run_leakfree_protoB import load_series_csv
    from stage4_exp_A4_ablation_suite import fit_type_routed_highbreakdown
    from task3_r3_protoA_and_scalers import flatten_windows_at
    from tsbad_eval import (distribute_patch_scores_to_points,
                            evaluate_score_official_tsbad, find_length_rank_official)
    path = resolve_csv_path(rec)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=rec['sha256']:
        raise ValueError('Raw file hash mismatch: '+rec['file'])
    raw, labels = load_series_csv(path)
    tr = int(rec['nominal_tr_index'])
    mid = tr + (len(raw)-tr)//2
    x,y = raw[tr:mid], raw[mid:]
    hist,test = labels[tr:mid],labels[mid:]
    assert len(raw)==rec['length'] and hist.sum()==rec['train_pos'] and (hist==0).sum()>=10
    dirty = np.lib.stride_tricks.sliding_window_view(hist,W).max(axis=1)>0
    avail = np.flatnonzero(~dirty)
    fallback = not len(avail)
    if fallback:
        avail = np.arange(len(dirty))
    refs = avail[np.linspace(0,len(avail)-1,min(2048,len(avail)),dtype=np.int64)]
    p = find_length_rank_official(y[:,0],rank=1)
    row = dict(sha256=rec['sha256'],tr=tr,representative=rec['file'],
               n_refs=len(refs),fallback=int(fallback),period=p)
    for label,fit in [('same',x), ('clean',x[hist==0])]:
        loc, sd, _ = fit_type_routed_highbreakdown(fit,schema_binary_mask=None)
        tx, ty = [np.clip((v-loc)/sd,-1e6,1e6).astype(np.float32) for v in [x,y]]
        bank = flatten_windows_at(tx,refs)
        n = len(y)-W+1
        distances = np.empty(n,dtype=np.float64)
        for i in range(0,n,8192):
            ids = np.arange(i,min(n,i+8192))
            q = flatten_windows_at(ty,ids)
            distances[i:i+len(ids)] = evaluate(q,bank,threads)
        assert np.all(np.isfinite(distances))
        score = distribute_patch_scores_to_points(distances,W,len(test))
        metrics = evaluate_score_official_tsbad(test,score,p,thre=250)
        row[label+'_AP'] = metrics['AP']*100
        row[label+'_VUS'] = metrics['VUS_PR']*100
    return row


def score(rd,threads,work):
    work.mkdir(parents=True,exist_ok=True)
    records = rd.drop_duplicates(['sha256','nominal_tr_index']).copy()
    records['budget'] = (records.length-records.nominal_tr_index)*records.channels
    records = records.sort_values('budget',ascending=False)
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as build:
        evaluate = kernel(build)
        rows=[]
        for k,rec in enumerate(records.to_dict('records')):
            cache=work/(rec['sha256']+'_'+str(rec['nominal_tr_index'])+'.json')
            if cache.is_file():
                out=json.loads(cache.read_text())
            else:
                out=measure(rec,evaluate,threads)
                tmp = cache.with_suffix('.'+str(os.getpid())+'.tmp')
                tmp.write_text(json.dumps(out,allow_nan=False))
                tmp.replace(cache)
            assert rec['file']==out['representative']
            assert rec['sha256']==out['sha256'] and rec['nominal_tr_index']==out['tr']
            rows.append(out)
            print(f"{k+1}/{len(records)}  {rec['file']}  {time.monotonic()-t:.1f}s",flush=True)
    pd.DataFrame(rows).sort_values('representative').to_csv(DIR/'prefix_unique.csv',index=False)


def summarize(rd):
    fresh = pd.read_csv(DIR/'prefix_unique.csv').rename(columns={'tr':'nominal_tr_index'})
    assert len(fresh)==len(rd.drop_duplicates(['sha256','nominal_tr_index']))==98
    columns = ['file','source_group','sha256','nominal_tr_index','train_pos',
               'unsup_delta_sc_AP','unsup_orcb_same_AP']
    tab=rd[columns].merge(fresh,on=['sha256','nominal_tr_index'],validate='m:1')
    assert len(tab)==114 and tab.fallback.sum()==6 and not tab.isna().any().any()
    assert tab.n_refs.between(3,2048).all() and tab.period.gt(0).all()
    for field in ['same_AP','same_VUS','clean_AP','clean_VUS']:
        assert tab[field].between(0,100).all()
    for metric in ['AP','VUS']:
        tab['delta_'+metric]=tab['clean_'+metric]-tab['same_'+metric]
    tab['AP_delta_drift']=tab.delta_AP-tab.unsup_delta_sc_AP
    tab['AP_same_drift']=tab.same_AP-tab.unsup_orcb_same_AP
    tab.to_csv(DIR/'prefix_files.csv',index=False,float_format='%.12g')
    print(tab[['delta_AP','delta_VUS','unsup_delta_sc_AP','AP_delta_drift','AP_same_drift']].mean())
    print(tab[['AP_delta_drift','AP_same_drift']].abs().max())
    tab[['delta_AP','delta_VUS','unsup_delta_sc_AP','AP_delta_drift','AP_same_drift']].agg(
        ['mean','min','max']).to_csv(DIR/'prefix_summary.csv',index_label='stat',float_format='%.12g')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--score', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--work', type=Path, help='Optional local checkpoint directory')
    args=ap.parse_args()
    if args.threads < 1:
        ap.error('Use a positive thread count')
    DIR.mkdir(parents=True,exist_ok=True)
    cohort = read_rd()
    if args.score:
        with tempfile.TemporaryDirectory() as wd:
            score(cohort,args.threads,args.work or Path(wd))
    summarize(cohort)

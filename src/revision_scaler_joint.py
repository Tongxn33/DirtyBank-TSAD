#!/usr/bin/env python3
"""Uniform R3-M Protocol A scaling/cleaning contrast, W=96, R<=2048, no GEMM.

From the project root, in order:
python src/revision_scaler_joint.py --prepare  # TSBAD_DATA_DIR required
python src/revision_scaler_joint.py --score --device cuda:0  # same raw data
python src/revision_scaler_joint.py  # bundled summaries, no GPU or raw CSVs
"""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from revision_scaler import ROOT, RES, OUT, OLD, manifest, weighted, paired, write

PLAN = OUT / 'scaler_joint_plan.csv'
FRESH = OUT / 'scaler_joint_fresh.csv'
SCALERS = ['HB','Robust','Prefix','Oracle']
SCORES = ['Dirty','B1','Std']
BASE = RES / 'phase2_experiments/pre_stage3_closure/table2_complete_R3_RawRobust_M_Eva.csv'
CACHED = OLD / 'stage45_patch/a2_1_scaler_macro_joint_M144.csv'


def load_inputs(rec):
    from paths import resolve_csv_path
    from run_leakfree_protoB import load_series_csv
    path = resolve_csv_path(rec)
    if hashlib.sha256(path.read_bytes()).hexdigest() != rec['sha256']:
        raise ValueError(f"SHA-256 mismatch: {rec['file']}")
    raw, labels = load_series_csv(path)
    tr = rec['nominal_tr_index']
    mid = tr + (len(raw)-tr)//2
    return raw, raw[tr:mid], raw[mid:], labels[mid:]


def scaling(raw, x):
    from stage4_exp_A4_ablation_suite import fit_type_routed_highbreakdown
    from task3_r3_protoA_and_scalers import fit_scaler
    binary = []
    for col in raw.T:
        v = np.unique(col)
        binary.append(len(v)<=2 and np.all((np.abs(v)<1e-6) | (np.abs(v-1)<1e-6)))
    return {'HB':fit_scaler(x,'HighBreakdown'), 'Robust':fit_scaler(x,'RobustScaler_sklearn'),
            'Prefix':fit_type_routed_highbreakdown(x)[:2],
            'Oracle':fit_type_routed_highbreakdown(x, schema_binary_mask=np.asarray(binary))[:2]}


def records():
    return {r['file']:r for r in json.loads((ROOT/'data/CLEAN_MANIFEST.json').read_text())['splits']['M_Eva']}


def prepare():
    # Reuse cached results only for identical inputs and operators. In particular,
    # identical aggregate AP alone does not justify reusing any other score.
    from paths import resolve_csv_path
    m = records()
    rows = []
    saved = {}
    for i, fn in enumerate(pd.read_csv(BASE).file):
        rec = m[fn]
        key = (rec['sha256'], rec['nominal_tr_index'])
        if key in saved:
            if hashlib.sha256(resolve_csv_path(rec).read_bytes()).hexdigest() != rec['sha256']:
                raise ValueError(f'SHA-256 mismatch: {fn}')
            row = dict(saved[key], file=fn)
        else:
            raw,x,y,_ = load_inputs(rec)
            scales = scaling(raw,x)
            row = {'file':fn, 'sha256':rec['sha256'], 'tr':rec['nominal_tr_index']}
            for k, (loc,sd) in scales.items():
                row[k+'_clip'] = int(sum(np.count_nonzero(np.abs((z-loc)/sd)>1e6) for z in (x,y)))
            row.update(Robust='Robust', Oracle='Oracle')
            # The baseline R3 HB track predates clipping. Reuse only when no
            # training or evaluation coordinate is outside +/-10^6.
            row['HB'] = 'HB' if row['HB_clip']==0 else 'score'
            row['Prefix'] = 'score'
            for k in ['HB','Prefix']:
                for target in ['Oracle','Robust'] + (['HB'] if k=='Prefix' else []):
                    if row[target]!='score' and all(np.array_equal(u,v) for u,v in zip(scales[k],scales[target])):
                        row[k]=row[target]
                        break
            saved[key] = row
        rows.append(row)
        if i%20==0:
            print(f'Checked {i+1}/138 files',flush=True)
    plan=pd.DataFrame(rows)
    assert len(plan)==138 and plan.file.is_unique and len(saved)==123
    plan.to_csv(PLAN,index=False)
    print('Files with clipping: ', (plan.filter(regex='_clip$')>0).sum().to_dict())
    print('New kernel calls per scaler: ', (plan.drop_duplicates(['sha256','tr'])[SCALERS]=='score').sum().to_dict())


def measure(x, y, labels, loc, sd, device):
    import torch
    from macro_defenses import WINDOW, compute_macro_3b_keep_mask, gpu_event_knn_chunk
    from task3_r3_protoA_and_scalers import flatten_windows_at
    from tsbad_eval import distribute_patch_scores_to_points
    from sklearn.metrics import average_precision_score
    zx,zy = [np.clip((z-loc)/sd,-1e6,1e6).astype(np.float32) for z in (x,y)]
    nr,nq = len(x)-WINDOW+1,len(y)-WINDOW+1
    ids=np.linspace(0,nr-1,min(2048,nr),dtype=np.int64)
    mode='donot_use_mm_for_euclid_dist'
    with torch.inference_mode():
        r=torch.from_numpy(flatten_windows_at(zx,ids)).to(device)
        t=torch.from_numpy(ids).to(device)
        keep=compute_macro_3b_keep_mask(torch.cdist(r,r,compute_mode=mode),scale_mode='std')
        mask=torch.from_numpy(keep).to(device)
        result=torch.empty((3,nq),device=device,dtype=torch.float32)
        chunk=max(256,min(2048,65536//x.shape[1]))
        for i in range(0,nq,chunk):
            j=min(nq,i+chunk)
            q=torch.from_numpy(flatten_windows_at(zy,np.arange(i,j,dtype=np.int64))).to(device)
            d=torch.cdist(q,r,compute_mode=mode)
            result[0,i:j]=torch.topk(d,3,largest=False).values.mean(1)
            result[1,i:j]=gpu_event_knn_chunk(d,t,2*WINDOW,5)[:,4]
            result[2,i:j]=torch.topk(d[:,mask],3,largest=False).values.mean(1)
        windows=result.cpu().numpy().astype(np.float64)
    if not np.isfinite(windows).all():
        raise ValueError('Non-finite distance')
    return {k:float(100 * average_precision_score(labels,distribute_patch_scores_to_points(w,WINDOW,len(y))))
            for k,w in zip(SCORES, windows)}


def score(device):
    import torch
    torch.set_num_threads(1)
    if device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(min(1., 8*1024**3 / torch.cuda.get_device_properties(device).total_memory),device=device)
    m=records()
    plan=pd.read_csv(PLAN).drop_duplicates(['sha256','tr'])
    todo=[(r,k) for _,r in plan.iterrows() for k in SCALERS if r[k]=='score']
    rows=[]
    for i,(r,k) in enumerate(todo):
        rec=m[r.file]
        assert rec['sha256']==r.sha256 and rec['nominal_tr_index']==r.tr
        raw,x,y,labels=load_inputs(rec)
        metrics=measure(x,y,labels,*scaling(raw,x)[k],device)
        rows.append({'file':r.file,'sha256':r.sha256,'tr':r.tr,'scaler':k,**metrics})
        print(f'{i+1}/{len(todo)} {k} {r.file} {metrics}',flush=True)
    pd.DataFrame(rows).to_csv(FRESH,index=False)


def summarize():
    plan=pd.read_csv(PLAN).merge(manifest(), on=['file','sha256'],validate='1:1')
    fresh=pd.read_csv(FRESH).set_index(['sha256','tr','scaler'],verify_integrity=True)
    a=pd.read_csv(BASE).set_index('file',verify_integrity=True)
    b=pd.read_csv(CACHED).query('in_matched_138==1').set_index('file',verify_integrity=True)
    check=pd.read_csv(RES/'task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv').merge(
        pd.read_csv(OLD/'exp_A4_ablations/a4_1_type_routed_scaler_M144.csv'),on=['file','source_group','train_pos'],
        validate='1:1').set_index('file')
    assert len(plan)==138 and (plan.tr==plan.nominal_tr_index).all()
    assert set(plan.file)==set(a.index)==set(b.index)
    assert set(fresh.index)=={(r.sha256,r.tr,k) for _,r in plan.iterrows() for k in SCALERS if r[k]=='score'}
    dirty_check={'HB':'HighBreakdown_dirty_3nn_AP','Robust':'RobustScaler_sklearn_dirty_3nn_AP',
                 'Oracle':'dirty_AP','Prefix':'unsup_dirty_AP'}
    rows=[]
    for _,r in plan.iterrows():
        fn=r.file
        cache={'HB':100*a.loc[fn,['dirty_3nn_AP','b1_w2_ev5th_AP','p3b_B8_m3_std25_AP']].to_numpy(float)}
        for k,name in [('Robust','RobustScaler'),('Oracle','SchemaRoutedHB')]:
            cache[k]=b.loc[fn,[name+'_'+s+'_AP' for s in ('dirty_3nn','b1_w2_ev5th','p3b_std')]].to_numpy(float)
        row={'file':fn,'sha256':r.sha256,'source_group':r.source_group}
        for k in SCALERS:
            if r[k]=='HB':
                assert r[k+'_clip']==0
            vals=cache[r[k]] if r[k]!='score' else fresh.loc[(r.sha256,r.tr,k),SCORES].to_numpy(float)
            np.testing.assert_allclose(vals[0],check.loc[fn,dirty_check[k]],atol=1e-6,rtol=0,err_msg=fn+' '+k)
            row.update({k+'_'+name:v for name,v in zip(SCORES,vals)})
        rows.append(row)
    frame = pd.DataFrame(rows)
    write('joint_files',frame)
    # Check the numerical intervention against the original uncapped HB track.
    # Nine files trigger the cap. Checking Dirty alone misses changes to pruning.
    cap=plan[['file','source_group','sha256','HB_clip']].merge(frame,validate='1:1')
    for metric,stem in zip(SCORES,['dirty_3nn_AP','b1_w2_ev5th_AP','p3b_B8_m3_std25_AP']):
        cap['shift_'+metric]=cap['HB_'+metric]-100*cap.file.map(a[stem])
    cap['shift_margin']=cap.shift_Std-cap.shift_B1
    cols=['shift_Dirty','shift_B1','shift_Std','shift_margin']
    np.testing.assert_allclose(cap.loc[cap.HB_clip==0,cols],0.,rtol=0,atol=1e-6)
    write('joint_clipping',cap.loc[cap.HB_clip>0,['file','source_group','sha256','HB_clip',*cols]])
    means,stats,loo=[],[],[]
    for w,f in weighted(frame):
        contrasts={}
        for k in SCALERS:
            means.append({'weight':w,'n':len(f),'scaler':k,**{s:f[k+'_'+s].mean() for s in SCORES}})
            for ref in ['B1','Dirty']:
                contrasts[k+'_Std-'+ref]=f[k+'_Std']-f[k+'_'+ref]
        for k in ['Robust','Prefix','Oracle']:
            contrasts['DiD_HB-'+k]=contrasts['HB_Std-B1']-contrasts[k+'_Std-B1']
        stats.extend(paired(f,contrasts,{'weight':w},loo))
    write('joint',means)
    write('joint_paired',stats)
    write('joint_loso',loo)
    print('Verified 552 paired Dirty APs against the original clipped runs.')
    print(pd.DataFrame(means).round(4).to_string(index=False))
    print(pd.DataFrame(stats).round(4).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--score',action='store_true')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.prepare:
        prepare()
    if args.score:
        score(args.device)
    if not args.prepare or args.score:
        summarize()

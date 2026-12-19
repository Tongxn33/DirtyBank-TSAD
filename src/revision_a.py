"""Protocol A: paired, source-resampled summaries and source deletion diagnostics.

The main opponent is chosen once per track/weighting on AP. The separate
reselection columns repeat that choice *inside* every draw as a descriptive
sensitivity analysis, not a selection-adjusted significance test.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paths import CLEAN_MANIFEST, RESULTS_DIR
from stage4_partB_aggregations import METHODS_14, TRACKS, BEST_TRAD_NONDIRTY

OUT = RESULTS_DIR / "revision"
B = 10000
NAMES = METHODS_14
TRAD = np.arange(1,9)
MAC = [10,11,12]


def resample(groups, x):
    labels, idx = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(labels), x.shape[1]))
    np.add.at(sums, idx, x)
    ns = np.bincount(idx)
    # Same source draws as cluster_boot_ci_and_p, vectorized over methods.
    picks = np.random.default_rng(2027).integers(len(labels), size=(B,len(labels)))
    weights = np.zeros((B,len(labels)))
    np.add.at(weights, (np.arange(B)[:,None], picks), 1)
    boots = (weights @ sums) / (weights @ ns)[:,None]
    loo = (x.sum(axis=0)-sums)/(len(x)-ns)[:,None]
    return labels, boots, loo


def main():
    manifest=json.loads(CLEAN_MANIFEST.read_text())['splits']
    means, contrasts, deletion = [],[],[]
    for track,split in TRACKS:
        name = track[:2]+'-'+split[0]
        d = pd.read_csv(RESULTS_DIR/f'phase2_experiments/pre_stage3_closure/table2_complete_{track}.csv')
        assert d.file.is_unique
        meta = pd.DataFrame(manifest[split]).set_index('file').loc[d.file]
        assert np.array_equal(meta.source_group,d.source_group)
        d['sha']=meta.sha256.values
        assert d.groupby('sha').source_group.nunique().max()==1
        assert d.groupby('sha').train_pos.nunique().max()==1
        cols = [m+'_'+stat for stat in ['AP','VUS'] for m in NAMES]
        assert np.isfinite(d[cols].to_numpy()).all() and d[cols].min().min()>=0 and d[cols].max().max()<=1
        d[cols] *= 100.
        hashes = d.groupby(['sha','source_group','train_pos'],as_index=False)[cols].mean()
        for weight,f in [('file',d),('hash',hashes)]:
            x = f[cols].to_numpy()
            sources, boot, loo = resample(f.source_group, x)
            best = TRAD[np.argmax(x.mean(axis=0)[TRAD])]
            if weight=='file':
                assert NAMES[best] == BEST_TRAD_NONDIRTY[track]
            reselect = TRAD[np.argmax(boot[:,TRAD],axis=1)]
            looref = TRAD[np.argmax(loo[:,TRAD],axis=1)]
            keys=dict(track=name, weight=weight,n=len(f),sources=len(sources))
            for k,m in enumerate(NAMES):
                for label,mask in [('all',np.ones(len(f),bool)),('RD',f.train_pos>0),('ZD',f.train_pos==0)]:
                    ap,vus = x[mask][:,[k,k+14]].mean(axis=0)
                    means.append(dict(**keys,subset=label,subset_n=int(mask.sum()),method=m,AP=ap,VUS=vus,
                                      opponent=NAMES[best],AP_vs_dirty=ap-x[mask,0].mean()))
            for metric, offset in [('AP',0),('VUS',14)]:
                for i,j in [(13,0),(11,12)]+[(i,j) for i in MAC for j in (best,0)]:
                    a, b = i+offset,j+offset
                    delta = boot[:,a]-boot[:,b]
                    left = loo[:,a]-loo[:,b]
                    is_best = j==best
                    dyn = boot[:,a]-boot[np.arange(B),reselect+offset] if is_best else delta
                    dropped = loo[:,a]-loo[np.arange(len(sources)),looref+offset] if is_best else left
                    lo,hi = np.percentile(delta,[2.5,97.5])
                    rlo,rhi = np.percentile(dyn,[2.5,97.5])
                    p=min(1.,2*(1+min((delta<=0).sum(),(delta>=0).sum()))/(B+1))
                    ref='best_trad' if is_best else NAMES[j]
                    base=dict(**keys,metric=metric,method=NAMES[i],ref=ref,opponent=NAMES[j])
                    contrasts.append(dict(**base,delta=(x[:,a]-x[:,b]).mean(),ci_low=lo,ci_high=hi,
                        p=p,opponent_switch_rate=(reselect!=best).mean() if is_best else 0.,
                        reselect_lo=rlo,reselect_hi=rhi,loso_min=left.min(),loso_max=left.max(),
                        loso_reselected_min=dropped.min(),loso_reselected_max=dropped.max()))
                    for k,src in enumerate(sources):
                        deletion.append(dict(**base,excluded=src,delta=left[k],reselected_delta=dropped[k],
                            reselected_opponent=NAMES[looref[k]] if is_best else NAMES[j]))
    c=pd.DataFrame(contrasts)
    for _,g in c[c.ref=='best_trad'].groupby(['weight','metric']):
        assert len(g)==18
        p=g.p.sort_values()
        c.loc[p.index,'holm18']=np.minimum(1.,np.maximum.accumulate(p.to_numpy()*np.arange(18,0,-1)))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table in [('means',pd.DataFrame(means)),('contrasts',c),('loso',pd.DataFrame(deletion))]:
        table.to_csv(OUT/f'a_{name}.csv',index=False,float_format='%.8f')
    print(c[(c.method=='oracle_cb')&(c.metric=='AP')][['track','weight','n','delta','ci_low','ci_high','loso_min','loso_max']].to_string(index=False))
    print(c[(c.holm18<.05)][['track','metric','weight','method','holm18','reselect_lo','loso_reselected_min']].to_string(index=False))


if __name__=='__main__':
    main()

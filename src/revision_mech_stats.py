"""Check design invariants before computing matched mechanism contrasts."""
import numpy as np
import pandas as pd
from revision_mechanisms import records, OUT, SEEDS, BLOCKS


def pair(rows, key, frame, values):
    for metric, vec in values.items():
        v=vec.dropna()
        assert np.isfinite(v).all() and len(v)>0
        g=frame.loc[v.index,'source']
        counts=g.value_counts(sort=False).sort_index().to_numpy()
        sums=v.groupby(g).sum().sort_index().to_numpy()
        rng=np.random.default_rng(2027)
        idx=rng.integers(len(sums),size=(10000,len(sums)))
        b=sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
        loso=(v.sum()-sums)/(len(v)-counts)
        rows.append(dict(**key,metric=metric,n=len(v),sources=len(sums),mean=v.mean(),
                         ci_low=np.percentile(b,2.5),ci_high=np.percentile(b,97.5),
                         loso_min=loso.min(),loso_max=loso.max(),positive_sources=(sums>0).sum()))


def read_task(task):
    files=[]
    for sp in ['U_Eva','M_Eva']:
        for rec in records(sp,task):
            path=OUT/f'mech_{task}'/(sp+'_'+rec['sha256']+'.csv')
            data=pd.read_csv(path,dtype={'cell':str})
            assert data.file.eq(rec['file']).all() and data.source.eq(rec['source_group']).all()
            assert data.split.eq(sp[0]).all()
            assert len(data)==dict(placement=24,queries=27,spikes=8)[task]
            assert not data.duplicated(['seed','track','morph','cell']).any()
            assert set(data.seed)==set(SEEDS if task!='spikes' else SEEDS[:1])
            if task=='placement':
                assert data.groupby(['seed','track'])[['point_pct','win_pct']].nunique().eq(1).all().all()
                assert set(data.cell.astype(int))==set(BLOCKS)
                assert (data.cell.astype(int)==data.bank_blocks).all()
            if task=='queries':
                assert data.clean_ap.max()-data.clean_ap.min()<1e-5
                assert data['any_n'].min()>0
                assert data['normal_n'].nunique()==1
                assert (data['any_n']==data.edge_n+data.full_n).all()
                assert data['any_minus_normal_hit'].isna().eq(data.normal_n==0).all()
            if task=='spikes':
                assert data.groupby('morph')[['point_pct','win_pct','bank_pct']].nunique().eq(1).all().all()
                assert set(data.cell)=={'0.000_0','0.001_100','0.001_1000','0.005_1000'}
            files.append(data)
    data=pd.concat(files,ignore_index=True)
    keys=['split','track','morph','cell','file','source']
    assert np.isfinite(data.dirty_ap).all()
    means=data.drop(columns='seed').groupby(keys,as_index=False).mean(numeric_only=True)
    groups=means.groupby(keys[:4])
    summary=groups.mean(numeric_only=True)
    summary['n']=groups.size()
    summary['sources']=groups.source.nunique()
    if task=='queries':
        summary['n_paired']=groups.any_minus_normal_hit.count()
        summary['n_fully_anomalous']=groups.full_hit.count()
    if task=='spikes':
        for scale in ['std','iqr']:
            key=scale+'_no_spike_retained'
            summary[key+'_n']=groups[key].count()
    summary.to_csv(OUT/f'mech_{task}.csv',float_format='%.8f')
    return means


def summarize():
    rows=[]
    df=read_task('placement')
    for (split,track),sub in df.groupby(['split','track']):
        long=sub[sub.cell=='8'].set_index('file')
        short=sub[sub.cell=='2'].set_index('file')
        values={k:long[k]-short[k] for k in ['3a_gain','std_gain','iqr_gain','dirty_ap',
                'support','support_ge4','std_ordinary_retained','bank_pct']}
        pair(rows,dict(test='placement',split=split,track=track,condition='8 minus 2'),long,values)
    df=read_task('queries')
    for (split,cell),sub in df.groupby(['split','cell']):
        pair(rows,dict(test='queries',split=split,track='R3',condition=cell),sub,
             {k:sub[k] for k in ['ap_shift','any_minus_normal_bounded','any_minus_normal_anyhit','any_minus_normal_hit']})
    for (split,morph),sub in df.groupby(['split',df.cell.str[:2]]):
        es=sub[sub.cell==morph+'_ES'].set_index('file')
        cs=sub[sub.cell==morph+'_CS'].set_index('file')
        pair(rows,dict(test='query_es_minus_cs',split=split,track='R3',condition=morph),es,
             {k:es[k]-cs[k] for k in ['ap_shift','any_minus_normal_bounded','any_minus_normal_hit']})
    df=read_task('spikes')
    df['std_minus_iqr']=df.std_ap-df.iqr_ap
    for (split,morph),sub in df.groupby(['split','morph']):
        for key,cell in [('0.000_0','0.001_100'), ('0.000_0','0.001_1000'), ('0.000_0','0.005_1000'),
                         ('0.001_100','0.001_1000'), ('0.001_1000','0.005_1000')]:
            base=sub[sub.cell==key].set_index('file')
            z=sub[sub.cell==cell].set_index('file')
            lab=morph+' '+cell+(' minus '+key if key!='0.000_0' else '')
            pair(rows,dict(test='spikes',split=split,track='R3',condition=lab),z,
                 {k:z[k]-base[k] for k in ['std_ordinary_retained','iqr_ordinary_retained',
                  'std_clean_retained','iqr_clean_retained','dirty_ap','std_ap','iqr_ap','std_gain','iqr_gain',
                  'std_minus_iqr','std_no_spike_retained','iqr_no_spike_retained']})
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'mech_contrasts.csv',index=False,float_format='%.8f')
    print(out[out.metric.isin(['std_gain','any_minus_normal_bounded'])].round(3).to_string(index=False))


if __name__=='__main__':
    summarize()

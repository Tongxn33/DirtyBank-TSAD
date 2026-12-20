"""Recompute V6 protocol diagnostics. --raw rebuilds ordered-header signatures."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from paths import CLEAN_MANIFEST, RESULTS_DIR as R, resolve_csv_path

OUT = R/'v6'/'controls'
IDS = ['split','file']
def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10f')

def signature(rec):
    p = resolve_csv_path(rec)
    with p.open('rb') as fp:
        h = hashlib.sha256()
        for chunk in iter(lambda:fp.read(1024*1024),b''):
            h.update(chunk)
    assert h.hexdigest()==rec['sha256'],p.name
    with p.open(encoding='utf-8-sig', newline='') as fp:
        names = [x.strip() for x in next(csv.reader(fp))[:-1]]
    assert len(names)==rec['channels']
    return hashlib.sha256(json.dumps(names,ensure_ascii=True).encode()).hexdigest()

def summarize(part, grp, field):
    v=part[field]
    s=part.groupby('source',sort=True)[field].agg(['sum','size','mean'])
    row=dict(subset=grp,metric=field,n=len(part),sources=len(s),avg=v.mean(),median=v.median(),
             q25=v.quantile(.25),q75=v.quantile(.75),positive=(v>1e-9).sum(),source_mean=s['mean'].mean())
    if len(s)>1:
        loo=(v.sum()-s['sum'])/(len(v)-s['size'])
        row.update(loso_min=loo.min(),loso_max=loo.max(),no_SVDB=loo.get('SVDB',np.nan))
    # Very small subsets are described only. All subgroup intervals are exploratory.
    if len(s)>=4:
        draw=np.random.default_rng(2027).integers(len(s),size=(10000,len(s)))
        boot=s['sum'].to_numpy()[draw].sum(1)/s['size'].to_numpy()[draw].sum(1)
        row['low'],row['high']=np.quantile(boot,[.025,.975])
    return row

def main(raw=False):
    OUT.mkdir(parents=True, exist_ok=True)
    man=json.loads(CLEAN_MANIFEST.read_text())['splits']
    records=[dict(x,split=sp) for sp in ['U_Eva','M_Eva'] for x in man[sp]]
    if raw:
        save(pd.DataFrame([dict(split=x['split'],file=x['file'],sha256=x['sha256'],
                                header=signature(x)) for x in records]),'headers')
    headers=pd.read_csv(OUT/'headers.csv').set_index(IDS,verify_integrity=True)
    assert len(headers)==len(records)==530
    assert all(headers.loc[(r['split'],r['file']),'sha256']==r['sha256'] for r in records)
    files=pd.read_csv(R/'evidence/injection_cells.csv')
    bounds=files[IDS+['eval_start','eval_stop','source_group']].drop_duplicates()
    assert len(bounds)==213 and not bounds.duplicated(IDS).any()
    unique=headers.loc[~headers.reset_index().duplicated(['split','sha256'],keep=False).values]
    assert pd.MultiIndex.from_frame(bounds[IDS]).isin(unique.index).all()
    slots=pd.read_csv(R/'evidence/injection_slots.csv')
    slots['protocol']=slots.donor_mode.str.split('_').str[0].map({'CrossSeries':'CS','EventSplit':'ES','Naive':'naive'})
    keys=IDS+['seed','morph']
    assert len(slots)==40257 and slots.protocol.notna().all()
    grouped=slots.groupby(keys+['slot'])
    assert (grouped.protocol.nunique()==3).all() and (grouped[['start','stop']].nunique()==1).all().all()
    slots=slots.merge(bounds, on=IDS,validate='m:1')
    peer=bounds.rename(columns={'file':'donor_file','eval_start':'peer_start','eval_stop':'peer_stop'})
    slots=slots.merge(peer.drop(columns='source_group'),on=['split','donor_file'],how='left',validate='m:1')
    es=slots.protocol=='ES'
    cs=slots.protocol=='CS'
    assert (slots.loc[es,'event_stop']<=slots.loc[es,'eval_start']).all() and (slots.loc[es,'file']==slots.loc[es,'donor_file']).all()
    target=headers.loc[pd.MultiIndex.from_frame(slots[IDS])]
    donor=headers.loc[pd.MultiIndex.from_frame(slots[['split','donor_file']])]
    assert (target.sha256.to_numpy()[cs]!=donor.sha256.to_numpy()[cs]).all()
    slots['other_suffix']=cs & (slots.peer_start<=slots.event_start) & (slots.event_stop<=slots.peer_stop)
    slots['different_header']=cs & (target.header.to_numpy()!=donor.header.to_numpy())
    slots['event']=slots.groupby(['split','donor_file','event_start','event_stop']).ngroup()
    slots=slots[es|cs].copy()
    slots['morph']=slots.morph.str[:2]
    slots['split']=slots.split.str[0]
    per=slots.groupby(keys+['protocol'],as_index=False).agg(source=('source_group','first'),
            n_slots=('slot','size'),n_events=('event','nunique'),n_tiled=('tiled','sum'),
            peer_suffix=('other_suffix','sum'),header_mismatch=('different_header','sum'))
    save(per,'history')
    sub=per.groupby(IDS+['morph'],as_index=False).agg(n=('seed','size'),reflected=('n_tiled','sum'))
    assert sub.n.eq(6).all()
    bad=per.groupby(IDS,as_index=False).header_mismatch.sum()
    eligible=slots.query("protocol=='ES' and morph=='M3'")[IDS+['candidates']].drop_duplicates()
    assert len(eligible)==213
    scores=pd.read_csv(R/'final/paired/targets.csv')
    scores=scores.merge(sub,on=IDS+['morph'],validate='m:1').merge(bad,on=IDS,validate='m:1').merge(eligible,on=IDS,validate='m:1')
    assert len(scores)==213*9
    scores['reduction']=scores['3b-std_reduction']
    scores['abs_diff']=scores.AP_delta.abs()-scores['3b-std_D_filtered'].abs()
    rows=[]; details=[]
    for (track,sp,p),g in scores.groupby(['track','split','morph']):
        groups={'all':g,'no_reflection':g[g.reflected==0]}
        if sp=='M': groups['same_headers']=g[g.header_mismatch==0]
        if p=='M3':
            groups.update(single=g[g.candidates==1],multiple=g[g.candidates>1])
        for group,part in groups.items():
            for col in ('AP_delta','reduction','abs_diff'):
                row=summarize(part,group,col)
                rows.append(dict(track=track,split=sp,morph=p,**row))
        for src,v in g.groupby('source'):
            details.append(dict(track=track,split=sp,morph=p,source=src,n=len(v),
               reduction=v.reduction.mean(),without_source=g[g.source!=src].reduction.mean()))
    summary=pd.DataFrame(rows)
    save(summary,'sensitivity')
    save(pd.DataFrame(details),'sources')
    base=summary.query("subset=='all' and metric=='reduction'").reset_index(drop=True)
    archived=pd.read_csv(R/'final/paired/filters.csv').query("method=='3b-std'").sort_values(['track','split','morph'])
    np.testing.assert_allclose(base[['avg','low','high']],archived[['reduction','reduction_lo','reduction_hi']],atol=2e-9,rtol=0)
    print('By layout: positive lower endpoint / positive under source weights / positive after any one source omission')
    print(base.groupby('morph')[['low','source_mean','loso_min']].agg(lambda v:sum(v>0)))
    print('Strict reflection-free targets, all seeds and both pools')
    print(summary.query("metric=='AP_delta' and subset=='no_reflection'").groupby(['split','morph']).agg(n=('n','first'),sources=('sources','first'),min=('avg','min'),max=('avg','max')))
    print('ES and CS distinct events')
    print(per.groupby(['morph','protocol']).n_events.agg(['median',lambda v:sum(v==1)]))
    print('Peer role overlap and signal header mismatches')
    print(per[per.protocol=='CS'].groupby('split')[['n_slots','peer_suffix','header_mismatch']].sum())
    print(per.groupby(IDS)[['peer_suffix','header_mismatch']].sum().gt(0).groupby(level=0).sum())
    print('AP and gap reduction checks passed')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    main(p.parse_args().raw)

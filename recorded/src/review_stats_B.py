"""Realized exposure, source pairing, archival agreement, matched controls and restricted donors."""
from review_data import *
from review_stats import *
import sys,gzip
from functools import lru_cache
from pathlib import Path
@lru_cache(maxsize=250)
def plan(k):
    return json.loads(gzip.decompress((out/'B_manifest'/(keyid(k)+'.json.gz')).read_bytes()))
def expo():
    exp=[]
    for k in cohortB():
        p=plan(k)
        for v in p['rows']:
            exp.append(dict(file=k[1],split=k[0],source=p['source'],short=p['H']<960,H=p['H'],suffix=p['T']-p['cut'],
                     redrawn=sum(z['replaced'] for z in v['arms'].get('DS',[])) if v['rate']==20 else np.nan,
                     **{c:v[c] for c in ['seed','morph','rate','point_pct','win_pct','bank_pct','bank_size','bank_n']}))
    z=pd.DataFrame(exp)
    assert len(z)==7668
    assert z.redrawn.sum()==5721
    assert z[z.redrawn>0].groupby(['split','file']).ngroups==210
    save(out/'B_exposure_seeds.csv',z)
    rows=[]
    for sp,g in [('all',z),('U',z[z.split=='U']),('M',z[z.split=='M'])]:
        for group,s in [('all',g),('short',g[g.short]),('long',g[~g.short])]:
            for (m,r),a in s.groupby(['morph','rate']):
                for name in ['point_pct','win_pct','bank_pct']:
                    rows.append(dict(split=sp,hist=group,morph=m,rate=r,measure=name,files=a.file.nunique(),n=len(a),
                         H_median=a.H.median(),suffix_median=a.suffix.median(),min=a[name].min(),q25=a[name].quantile(.25),
                         median=a[name].median(),q75=a[name].quantile(.75),max=a[name].max(),
                         saturated=(a[name]==100).sum(),sat_files=a.loc[a[name]==100,'file'].nunique()))
    save(out/'B_exposure.csv',rows)
def export(partial=False,subdir="B_runs",read_manifest=plan):
    rows=[]
    for p in sorted((out/subdir).glob('*.json.gz')):
        z=json.loads(gzip.decompress(p.read_bytes()))
        k=(z['split'],z['file']);a=read_manifest(k)
        assert z['suffix']==[a['cut'],a['T']] and z['source']==a['source']
        assert len(z['rows'])==16 and z['seed'] in [2027,2028,2029]
        if z['fit_id']:assert (out/'staging'/(z['fit_id']+'.json')).exists()
        r=len(a['starts'])
        for v in z['rows']:
            aps=np.array(v['ap'])*100
            assert np.isfinite(aps).all()
            row=dict(track=z['track'],split=k[0],file=k[1],source=z['source'],seed=z['seed'],
                     H=a['H'],rate=v['rate'],arm=v['arm'],morph=v['morph'],n=r,bank_n=v['bank_n'],
                     bank_pct=100.*v['bank_n']/r,dirty=aps[0],signal_sha256=v['history_sha256'])
            if v['arm']!='DS':
                assert len(aps)==12
                m=np.unpackbits(np.frombuffer(bytes.fromhex(''.join(v['masks'])),dtype=np.uint8).reshape(11,-1),axis=1)[:,:r]
                assert (m.sum(axis=1)==v['kept']).all()
                assert np.array_equal(np.array([m[:6,l:b].sum(axis=1) for l,b in z['block8']]),np.repeat(np.array(v['by_block'])[:,None],6,axis=1))
                row.update(kept=v['kept'],pct_keep=100*v['kept']/r,pct_dirty_retained=100*v['affected_kept']/v['kept'],
                           std=aps[1],block=aps[2:7].mean(),total=aps[7:].mean(),
                           std_net=aps[1]-aps[0],std_block=aps[1]-aps[2:7].mean(),std_total=aps[1]-aps[7:].mean(),
                           block_net=aps[2:7].mean()-aps[0],total_net=aps[7:].mean()-aps[0],
                           **{h:ap for h,ap in zip(z['fields'][2:],aps[2:])})
            rows.append(row)
    df=pd.DataFrame(rows)
    if partial:return df
    assert len(df)==1917*16 and not df.duplicated(['track','split','file','seed','morph','arm','rate']).any()
    g=df.groupby(['split','file','seed','morph','arm','rate'])
    assert g.signal_sha256.nunique().eq(1).all() and g.size().eq(3).all()
    assert df.groupby(['split','file','seed','morph','rate']).bank_n.nunique().eq(1).all()
    save(out/'B_seeds.csv',df)
    return df
def drift(df,partial=False):
    old=tab('stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv')
    old['arm']=old.donor_mode.str[:1].map({'N':'naive','E':'ES','C':'CS'})
    old['morph']=old.morph.str[:2];old['split']=old.split.str[0];old['track']=old.backbone.str[:2].str.upper()
    key=['track','split','file','seed','morph','arm']
    df=df[(df.rate==20)&(df.arm!='DS')]
    d=df.merge(old[key+['dirty20_AP','m3b_std_AP']],on=key,validate='one_to_one')
    assert len(d)==len(df)
    d['dirty_drift']=d.dirty-d.dirty20_AP;d['std_drift']=d['std']-d.m3b_std_AP
    if partial:print(d.groupby('track')[['dirty_drift','std_drift']].agg(['size','mean','min','max']).to_string());return
    save(out/'B_V1_drift.csv',d[key+['dirty_drift','std_drift']])
    rows=[]
    for (t,sp),z in d.groupby(['track','split']):
        for method in ['dirty','std']:
            x=z[method+'_drift'];u=x.abs()
            rows.append(dict(track=t,split=sp,method=method,n=len(x),mean=x.mean(),mae=u.mean(),median=u.median(),
                             p95=u.quantile(.95),max=u.max(),max_file=z.loc[u.idxmax(),'file']))
    save(out/'B_V1_agreement.csv',rows)
def calc():
    df=pd.read_csv(out/'B_seeds.csv')
    key=['track','split','file','source','H','rate','morph','seed']
    z=df[df.arm!='clean']
    cols=['dirty','std','std_net','std_block','std_total','pct_keep','bank_pct']
    wide=z.pivot(index=key,columns='arm',values=cols)
    wide.columns=['_'.join(c) for c in wide.columns];wide=wide.reset_index()
    assert (wide.bank_pct_ES==wide.bank_pct_CS).all()
    wide['gap']=wide.dirty_CS-wide.dirty_ES
    wide['std_gap']=wide.std_CS-wide.std_ES
    wide['reduction']=wide.gap-wide.std_gap
    wide['strict_gap']=wide.dirty_DS-wide.dirty_ES
    wide['strict_change']=wide.dirty_DS-wide.dirty_CS
    np.testing.assert_allclose(wide.reduction,wide.std_net_ES-wide.std_net_CS,atol=1e-8)
    probes=[]; strat=[]; control=[]
    cols=['dirty','std','block','total','std_net','block_net','total_net','std_block','std_total','pct_keep','pct_dirty_retained']
    keys=['track','split','morph','rate','arm']
    f=df[df.arm!='DS'].groupby(keys+['file','source'],as_index=False)[cols].mean()
    for k,v in f.groupby(keys):
        for w in ['file','source']:
            for row in effect(v,cols,w):control.append(dict(**dict(zip(keys,k)),**row))
    save(out/'B_controls.csv',control)
    cols=['dirty_ES','dirty_CS','gap','std_gap','reduction','strict_gap','strict_change','bank_pct_ES']
    keys=['track','split','morph','rate']
    g=wide.groupby(keys+['file','source','H'],as_index=False)[cols].mean()
    save(out/'B_targets_scored.csv',g)
    g['exposure_bin']=pd.cut(g.bank_pct_ES,[-1e-8,10,25,50,75,100,101],right=False,labels=['0-10','10-25','25-50','50-75','75-100','saturated'])
    for k,v in g.groupby(keys):
        meta=dict(zip(keys,k))
        used=[x for x in cols if k[-1]==20 or 'strict' not in x]
        for w in ['file','source']:
            for row in effect(v,used,w):
                probes.append(dict(**meta,**row,median_bank_pct=v.bank_pct_ES.median(),n_short=(v.H<960).sum()))
        for label,subset in [*list(v.groupby('exposure_bin',observed=True)),('short',v[v.H<960]),('long',v[v.H>=960]),('under50',v[v.bank_pct_ES<50])]:
            if len(subset):
                for row in effect(subset,['gap'],'file'):
                    strat.append(dict(**meta,bin=label,median_bank_pct=subset.bank_pct_ES.median(),**row))
    diff=g.set_index(['track','split','morph','source','file','rate'])['gap'].unstack()
    diff['increase']=diff[20]-diff[5]
    for k,v in diff.reset_index().groupby(keys[:3]):
        for w in ['file','source']:
            for row in effect(v,['increase'],w):probes.append(dict(**dict(zip(keys[:3],k)),rate='20-5',**row))
    save(out/'B_paired.csv',probes);save(out/'B_stratified.csv',strat)
    s=pd.DataFrame(probes)
    print(s[s.weight=='file'].groupby(['contrast','rate']).agg({'mean':['min','max',lambda x:(x>0).sum()],'lo':lambda x:(x>0).sum()}).to_string())
if __name__=='__main__':
    if 'exposure' in sys.argv:expo()
    elif 'partial' in sys.argv:drift(export(True),True)
    else:
        if 'archive' not in sys.argv:drift(export())
        calc()

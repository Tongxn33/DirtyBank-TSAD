"""Contrast explicit donor eligibility rules. Historical AP agreement cannot authenticate a draw log."""
from review_data import *
from review_stats import *
import review_stats_B as work
from review_stats_B import plan
import gzip,sys
from collections import Counter
extra=out/'B_singleton_manifest'
def load_alt(k):
    p=extra/(keyid(k)+'.json.gz')
    return json.loads(gzip.decompress(p.read_bytes())) if p.exists() else plan(k)
def execute():
    idx=tab('evidence/injection_slots.csv')
    idx=idx[idx.donor_mode.str.startswith('Cross')]
    assert len(idx)==13419
    rows=[];slots=[]
    for k in cohortB():
        a=plan(k);b=load_alt(k)
        for r,r2 in zip(a['rows'],b['rows']):
            if r['rate']!=20:continue
            meta=dict(file=k[1],split=k[0],seed=r['seed'],morph=r['morph'])
            assert r['arms']['ES']==r2['arms']['ES']
            for label,m in [('digest',r),('singleton',r2)]:
                draws=m['arms']['CS']
                blocked=sum(z['replaced'] for z in m['arms']['DS'])
                distinct=len({(x['donor_file'],x['event_start'],x['event_stop']) for x in draws})
                rows.append(dict(**meta,rule=label,replaced=blocked,n=len(draws),distinct=distinct,
                     ES_reflected=any(s['tiled'] for s in m['arms']['ES']),CS_reflected=any(s['tiled'] for s in draws)))
                for j,z in enumerate(draws):
                    slots.append(dict(**meta,rule=label,**z,suffix_overlap=m['arms']['DS'][j]['replaced']))
    z=pd.DataFrame(rows);df=pd.DataFrame(slots)
    save(out/'B_peer_reconstructions.csv',z)
    df.to_csv(out/'B_peer_draws.csv',index=False,float_format='%.17g')
    keep=['split','file','seed','morph','slot'];values=['donor_file','event_start','event_stop','offset','amplitude']
    f=df[df.rule=='digest'].set_index(keep).sort_index()
    g=df[df.rule=='singleton'].set_index(keep).sort_index()
    assert f.index.equals(g.index) and len(f)==13419
    delta=(f[values]!=g[values]).any(axis=1)
    print('changed slots',delta.sum(),'changed histories',delta.groupby(level=keep[:-1]).any().sum())
    for name,z in z.groupby('rule'):
        print(name,'overlap',z.replaced.sum(),'files',z.loc[z.replaced>0,'file'].nunique(),
             'M3 median',z[z.morph=='M3'].distinct.median(),'M3 one',sum(z[z.morph=='M3'].distinct==1))
def stats():
    z=tab("stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv")
    z=z[(z.source_group=='Exathlon') & z.split.str.startswith('U') & z.donor_mode.str.startswith('Cross')]
    ref={(r.backbone[:2].upper(),r.file,r.seed,r.morph[:2]):(r.dirty20_AP,r.m3b_std_AP) for r in z.itertuples()}
    results=[]
    for p in sorted((out/'B_singleton_runs').glob('*.json.gz')):
        cfg=json.loads(gzip.decompress(p.read_bytes()))
        primary=out/'B_runs'/p.name
        if not primary.exists():continue
        old=json.loads(gzip.decompress(primary.read_bytes()))
        for key in ['file','suffix','seed','track','ctrl_seed','fit_id']:assert cfg[key]==old[key]
        for a,b in zip(cfg['rows'],old['rows']):
            for h in ['arm','rate','morph','bank_n']:assert a[h]==b[h]
            if a['arm'] in ['ES','clean']:
                assert a['history_sha256']==b['history_sha256']
                np.testing.assert_allclose(a['ap'],b['ap'],atol=1e-8,rtol=1e-9)
            if a['arm']!='CS' or a['rate']!=20:continue
            t,fn,sd,m=cfg['track'],cfg['file'],cfg['seed'],a['morph']
            for i,key in enumerate(['dirty','std']):
                historical=ref[t,fn,sd,m][i]
                results.append(dict(track=t,file=fn,seed=sd,morph=m,method=key,archive=historical,
                       singleton=100*a['ap'][i],digest=100*b['ap'][i],
                       abs_single=abs(100*a['ap'][i]-historical),abs_digest=abs(100*b['ap'][i]-historical)))
    if not results:return
    df=pd.DataFrame(results)
    print(df.groupby(['track','method'])[['abs_single','abs_digest']].agg(['size','mean','max',lambda x:sum(x<1e-8)]).to_string())
    if len(df)==540:save(out/'B_peer_rule_agreement.csv',df)
def reconstruct():
    alt=out/'B_singleton_runs'
    assert len(list(alt.glob('*.json.gz')))==90
    saved=work.out
    folder=out/'singleton_first';folder.mkdir(exist_ok=True)
    # Construct the paired sample from executable runs, without averaging repeated arms across exports.
    orig=pd.read_csv(out/'B_seeds.csv')
    try:
        altdata=work.export(partial=True,subdir='B_singleton_runs',read_manifest=load_alt)
        assert len(altdata)==90*16
        keep=~((orig.source=='Exathlon') & (orig.split=='U'))
        df=pd.concat([orig[keep],altdata],ignore_index=True)
        assert len(df)==len(orig)
        k=['track','split','file','seed','rate','morph','arm']
        assert df.set_index(k).sort_index().index.equals(orig.set_index(k).sort_index().index)
        assert df.groupby(k[1:]).signal_sha256.nunique().eq(1).all()
        work.out=folder
        save(folder/'B_seeds.csv',df.sort_values(k))
        work.drift(df)
        work.calc()
    finally:work.out=saved
if __name__=='__main__':
    if 'manifests' in sys.argv:execute()
    elif 'partial' in sys.argv:stats()
    else:
        execute();stats();reconstruct()

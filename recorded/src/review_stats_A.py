"""All Table 3 cells from a single export. Reselect only within the eight traditional methods."""
from review_data import *
from review_stats import *
import sys
trad=['ok10','ok20','event3','event5','trim','rankmed','wkm','lof']
filters=['a','std','iqr']
methods=['dirty',*trad,'skip',*filters,'oracle']
metrics=['AP','VUS_PR']
def export():
    runs=out/'A_runs'; rows=[]
    flags=pd.read_csv(out/'A_boundaries.csv').set_index(['split','file'])
    assert flags.index.is_unique and set(flags.index)==set(cohortA())
    for path in sorted((out/'A_metrics').glob('*.json')):
        cfg=json.loads((runs/path.name).read_text()); k=(cfg['split'],cfg['file'])
        rec=records[k]; p=cfg['suffix'][0]
        assert p==rec['nominal_tr_index']+(rec['length']-rec['nominal_tr_index'])//2
        # Intervals are half open. A single event crosses iff both boundary samples are positive.
        f=flags.loc[k]
        assert f.digest==rec['sha256'] and f.mid==p and f.train_pos==cfg['train_pos'] and f.valid_starts>=3
        assert len(cfg['oracle'])==min(f.valid_starts,2048)
        assert 0<f.suffix_pos<rec['length']-p
        assert cfg['history']==[rec['nominal_tr_index'],int(p)] and cfg['suffix']==[p,rec['length']]
        assert cfg['metric']=={'R1':'chord','R2':'GEMM','R3':'direct'}[cfg['track']]
        assert cfg['stride']==(16 if cfg['track']=='R2' else 1)
        assert np.array_equal(starts(p-rec['nominal_tr_index']),cfg['reference'])
        assert cfg['seed'] in ([2027,2028,2029] if cfg['track']=='R1' else [2027])
        x=json.loads(path.read_text())
        assert set(x)==set(methods)
        if cfg['train_pos']==0:assert x['oracle']==x['dirty']
        if cfg['track']!='R3':assert (out/'staging'/(cfg['fit_id']+'.json')).is_file()
        rows.append(dict(track=cfg['track']+'-'+k[0],file=k[1],source=cfg['source'],digest=rec['sha256'],seed=cfg['seed'],
             H=p-rec['nominal_tr_index'],cross=int(f.left*f.right),RD=int(cfg['train_pos']>0),n=len(cfg['reference']),
             cb_n=len(cfg['oracle']),n_dirty=cfg['dirty_n'],**{h+'_'+mt:100*x[h][mt] for h in methods for mt in metrics}))
    assert len(rows)==2015,len(rows)
    save(out/'A_seeds.csv',rows)
def calc():
    scores=pd.read_csv(out/'A_seeds.csv')
    assert len(scores)==2015 and not scores.duplicated(['track','file','seed']).any()
    join=['track','file','source','digest','H','cross','RD','n','cb_n','n_dirty']
    sm=scores.groupby(join,as_index=False)
    df=sm.mean().drop(columns='seed')
    assert len(df)==1209 and len(df.query("cross==1"))==3*28
    save(out/'A_files.csv',df)
    means=[]; comparisons=[]; dynamic=[]; sensitivities=[]; freqs=[]
    for t,f in df.groupby('track'):
        assert len(f)==(265 if t[-1]=='U' else 138)
        assert f.file.is_unique and set(f[f.cross==1].file)==set(df[(df.track=='R1-'+t[-1])&(df.cross==1)].file)
        f=f.copy()
        f['rebuild']=f.oracle_AP-f.dirty_AP
        f['skip_gain']=f.skip_AP-f.dirty_AP
        for h in filters:f[h+'_vs_dirty']=f[h+'_AP']-f.dirty_AP
        for sub,z in [('all',f),('no_cross',f[f.cross==0]),('RD',f[f.RD==1]),
                  ('RD_equal',f[(f.RD==1)&(f.n==f.cb_n)]),('RD_equal_no_cross',f[(f.RD==1)&(f.n==f.cb_n)&(f.cross==0)]),
                  ('RD_no_cross',f[(f.RD==1)&(f.cross==0)]),('ZD',f[f.RD==0]),('crossing',f[f.cross==1])]:
            for w in ['file','source','digest']:
                for row in effect(z,['rebuild','skip_gain']+[h+'_vs_dirty' for h in filters],w):
                    sensitivities.append(dict(track=t,subset=sub,**row))
        for subset,z in [('all',f),('lofsafe',f[f.H>=306]),('long',f[f.H>=1628])]:
            values={}
            for weight in ['file','digest','source']:
                for mt in metrics:
                    data=weighted(z,[h+'_'+mt for h in methods],weight)
                    values[weight,mt]=data
                    if subset=='all':
                        for h,a in zip(methods,data[0]):
                            means.append(dict(track=t,weight=weight,metric=mt,method=h,mean=a))
            for weight in ['file','digest','source']:
                ap,rep,_,_=values[weight,'AP']
                j=1+np.argmax(ap[1:9])
                rep_j=1+np.argmax(rep[:,1:9],axis=1)
                if subset=='all':
                    for i in range(1,9):
                        freqs.append(dict(track=t,weight=weight,method=methods[i],selected=methods[i]==methods[j],probability=(rep_j==i).mean()))
                for mt in metrics:
                    m,b,loso,source=values[weight,mt]
                    for h in filters:
                        idx=methods.index(h)
                        info=dict(subset=subset,track=t,files=len(z),sources=len(source),weight=weight,metric=mt,method=h)
                        for fixed in dict.fromkeys(['file',weight]):
                            ix=1+np.argmax(values[fixed,'AP'][0][1:9])
                            loo=loso[:,idx]-loso[:,ix]
                            comparisons.append(dict(**info,selection=fixed,opponent=methods[ix],
                                 positive=int((source[:,idx]>source[:,ix]).sum()),loso_min=loo.min(),loso_max=loo.max(),
                                 **summarize(m[idx]-m[ix],b[:,idx]-b[:,ix])))
                        v=summarize(m[idx]-m[j],b[:,idx]-b[np.arange(B),rep_j])
                        del v['p']
                        dynamic.append(dict(**info,opponent=methods[j],**v))
    fixed=pd.DataFrame(comparisons)
    g=fixed.groupby(['subset','weight','selection','metric'])
    assert g.size().eq(18).all()
    fixed['holm18']=g.p.transform(holm)
    save(out/'A_means.csv',means)
    save(out/'A_fixed.csv',fixed)
    save(out/'A_reselection.csv',dynamic)
    save(out/'A_probabilities.csv',freqs)
    save(out/'A_subsets.csv',sensitivities)
    print(fixed.query("subset=='all' and selection=='file' and weight=='file' and holm18<.05").to_string(index=False))
if __name__=='__main__':
    if 'archive' not in sys.argv:export()
    calc()

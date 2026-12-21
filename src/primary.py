"""Primary paired estimates and traceable source diagnostics. No original-run AP inputs."""
import os, json
from pathlib import Path
import pandas as pd
import numpy as np
from review_stats import effect,save,holm
prior=Path(os.environ['PRIOR_ROOT'])/'results/revision2'
out=Path(os.environ['OUT_TABLES'])
out.mkdir(parents=True,exist_ok=True)
keys=['track','split','morph']
def read_csv(name):
    return pd.read_csv(prior/(name+'.csv'))
def main():
    tests=read_csv('B_tests')
    obs=read_csv('B_targets_scored')
    mats=read_csv('B_seeds')
    exp=read_csv('B_exposure_seeds')
    targets=read_csv('B_targets')
    assert len(targets)==213 and len(obs)==3834
    sat=exp.query("rate==20 and morph=='M3' and bank_pct==100")[['split','file']].drop_duplicates()
    meta=targets.merge(sat.assign(saturated=1),how='left',on=['split','file'],validate='one_to_one')
    meta['saturated']=meta.saturated.fillna(0).astype(int)
    obs=obs.merge(meta[['split','file','es_pool','saturated']],on=['split','file'],validate='many_to_one')
    base=mats.query("arm=='clean'").groupby(['track','split','file']).dirty.mean().rename('clean')
    obs=obs.join(base,on=['track','split','file'])
    cols=keys+['rate','source','file']
    arm=mats[mats.arm.isin(['ES','CS'])].groupby(cols+['arm'])[['std_block','std_total','std_net']].mean().unstack()
    arm.columns=['_'.join(i) for i in arm.columns]
    obs=obs.join(arm,on=cols,validate='one_to_one')
    obs['ES_change']=obs.dirty_ES-obs.clean
    obs['CS_change']=obs.dirty_CS-obs.clean
    assert obs.std_block_ES.notnull().all()
    use=['gap','reduction','std_gap','ES_change','CS_change',*arm.columns]
    group=obs.groupby(keys+['rate','source'])
    sources=group[use+['bank_pct_ES']].mean().join(group.size().rename('files')).reset_index()
    save(out/'primary_sources.csv',sources)
    save(out/'primary_targets.csv',obs.sort_values(cols))
    save(out/'primary_eligibility.csv',meta)
    mainrows=[];limits=[];omissions=[]
    ref=tests.set_index(keys+['rate','contrast','weight'])
    for cell,v in obs.groupby(keys+['rate']):
        info=dict(zip(keys+['rate'],cell))
        result=info.copy()
        for wt in ['file','source']:
            for row in effect(v,use,wt):
                name=row['contrast']
                if name in ('gap','reduction'):
                    old=ref.loc[cell+(name,wt)]
                    np.testing.assert_allclose([row[x] for x in ['mean','lo','hi','p','loso_min','loso_max']],old[['mean','lo','hi','p','loso_min','loso_max']].to_numpy(float),atol=1e-8,rtol=0)
                    for col in ('lo','hi','holm18','holm18_flip','loso_min','loso_max'):
                        result[wt+'_'+name+'_'+col]=old[col]
                result[wt+'_'+name]=row['mean']
            src=v.groupby('source',sort=True)[use].mean()
            for name in src.index:
                part=(src.drop(name) if wt=='source' else v[v.source!=name][use]).mean()
                omissions.append(dict(**info,weight=wt,omit=name,**part.to_dict()))
        mainrows.append(result)
        for name,g in [('no_M3_saturation',v[v.saturated==0]),('single_ES',v[v.es_pool==1]),('long',v[v.H>=960]),
                       ('below_50',v[v.bank_pct_ES<50]),('saturated_all',v[v.bank_pct_ES==100])]:
            if len(g)==0:continue
            for row in effect(g,['gap','reduction','std_block_ES','std_block_CS'],'file'):
                limits.append(dict(**info,restriction=name,**row))
    pr=pd.DataFrame(mainrows);omit=pd.DataFrame(omissions);restr=pd.DataFrame(limits)
    save(out/'primary_cells.csv',pr)
    save(out/'primary_omit.csv',omit)
    save(out/'primary_restrictions.csv',restr)
    for r in [5,20]:
        sub=pr[pr.rate==r];q=omit[omit.rate==r]
        print('rate',r)
        print(sub[['file_gap','file_gap_loso_min','file_gap_loso_max','source_gap','file_std_gap','file_reduction']].agg(['min','max']).round(5).to_string())
        print('holm',(sub.file_gap_holm18<.05).sum(),(sub.file_gap_holm18_flip<.05).sum(),'lower >0',(sub.file_gap_lo>0).sum())
        print('negative omissions',q.query("weight=='file' and gap<=0")[keys+['omit','gap']].round(4).to_string(index=False))
        print(exp[exp.rate==r].groupby('morph').bank_pct.median().to_dict())
    g=pr[pr.rate==20];q=omit.query("rate==20 and morph!='M3'")
    print('localized limits by weight',q.groupby('weight')[['reduction','std_block_ES']].min().to_string())
    print('exceptions',q[q.std_block_ES<=0][keys+['omit','weight','std_block_ES']].to_string(index=False))
    print('M3 reduction',g[g.morph=='M3'][keys+['file_reduction','file_reduction_lo','source_reduction']].round(4).to_string(index=False))
    print('single event',restr.query("restriction=='single_ES' and morph=='M3' and rate==20 and contrast=='reduction'")['mean'].round(4).tolist())
    print('unsaturated',restr.query("restriction=='no_M3_saturation' and contrast=='gap' and rate==20")[['files','sources','mean','lo']].agg(['min','max']).to_string())
    print('low rate saturation',restr.query("restriction=='saturated_all' and contrast=='gap' and rate==5")[keys+['files','sources','mean','lo','hi']].round(3).to_string(index=False))
    print('r3 M M3',obs.query("rate==20 and track=='R3' and split=='M' and morph=='M3'").gap.agg(['mean','median',lambda x:(x>0).sum()]).to_dict())
    print('block',g[['file_std_block_ES','source_std_block_ES','file_std_block_CS']].agg(['min','max']).to_string())
if __name__=='__main__':main()

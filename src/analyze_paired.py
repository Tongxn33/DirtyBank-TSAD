"""Offline check and analysis of the 20% paired comparison. Input AP is on [0,1]."""
import os,json
import numpy as np
import pandas as pd
from pathlib import Path
from m1_plan import gz,read,base,prev,plan,tasks,dump,stem
from review_stats import effect,save,holm
from primary import out,keys
store=Path(os.environ['DIRECTORY_PAIR'])
heads=['dirty','a','std','iqr']
def trace(tracks):
    naive={}
    for r in read(base/'results/evidence/injection_slots.csv'):
        if r['donor_mode'].startswith('Naive'):
            k=(r['split'][0],r['file'],int(r['seed']),r['morph'][:2],int(r['slot']))
            assert k not in naive
            naive[k]=r
    assert len(naive)==13419
    rows=[];delta=[];count=0;reuse=[]
    for k,sd in tasks():
        p=plan(k)
        m={r['morph']:r for r in p['rows'] if r['rate']==20 and r['seed']==sd}
        n=len(p['starts'])
        for t in tracks:
            fn='B_'+t+'_'+str(sd)+'_'+stem(k)+'.json.gz'
            z=gz(store/fn)
            old=gz(prev/'B_runs'/fn)
            for col in ['file','split','source','track','seed','history','suffix','stride','fit_id','manifest','block8','batch','metric','scaler']:
                assert z[col]==old[col],(col,fn)
            assert z['file']==k[1] and z['seed']==sd and z['split']==k[0] and z['track']==t
            assert z['suffix']==[p['cut'],p['T']] and z['history']==[0,p['H']]
            assert z['fields']==['Dirty','3a','std','iqr'] and len(z['rows'])==10
            assert z['block10']==[[j*n//10,(j+1)*n//10] for j in range(10)]
            reference={(v['morph'],v['arm']):v for v in old['rows'] if v['rate'] in (0,20) and v['arm']!='DS'}
            for v in z['rows']:
                a=v['arm'];b=v['morph'];draws=v['draws']
                if a=='naive':
                    assert len(draws)==len(m[b]['arms']['ES']) and v['bank_n']==m[b]['bank_n']
                    for j,d in enumerate(draws):
                        slot=naive[(*k,sd,b,j)]
                        assert d['event_start']>=p['cut'] and d['donor_file']==k[1]
                        for col,val in d.items():
                            if col=='amplitude':assert abs(float(slot[col])-val)<1e-14
                            else:assert str(val)==slot[col],(fn,col,slot[col],val)
                        count+=1
                else:
                    orig=reference.pop((b,a))
                    assert draws==([] if a=='clean' else m[b]['arms'][a])
                    assert v['history_sha256']==orig['history_sha256'] and v['bank_n']==orig['bank_n']
                    assert v['masks'][0]==orig['masks'][0] and not v['mismatch_std_mask']
                    diff=[100*(v['ap'][j]-orig['ap'][i]) for i,j in enumerate([0,2])]
                    np.testing.assert_allclose(diff,v['bridge_pp'],atol=1e-10,rtol=0)
                    delta.extend(map(abs,diff))
                if b=='M3' and t==tracks[0]:
                    unique=len({(d['donor_file'],d['event_start'],d['event_stop']) for d in draws})
                    reuse.append(dict(split=k[0],file=k[1],seed=sd,arm=a,distinct=unique,es_pool=p['es_pool']))
                assert len(v['masks'])==len(v['kept'])==2
                for bits,c in zip(v['masks'],v['kept']):
                    assert int(np.unpackbits(np.frombuffer(bytes.fromhex(bits),np.uint8))[:n].sum())==c
                assert len(v['ap'])==len(v['window_sha256'])==4
                assert all(0<=value<=1 for value in v['ap'])
                rows.append(dict(track=t,split=k[0],file=k[1],seed=sd,source=z['source'],H=p['H'],morph=b,arm=a,
                       bank_n=v['bank_n'],signal_hash=v['history_sha256'],**dict(zip(heads,np.array(v['ap'])*100))))
            assert not reference
    g=pd.DataFrame(rows)
    h=g.groupby(['split','file','seed','morph','arm'])
    assert h.signal_hash.nunique().eq(1).all() and h.size().eq(len(tracks)).all()
    assert len(g)==639*len(tracks)*10 and count==13419*len(tracks)
    assert max(delta)<1e-8,max(delta)
    return g,dict(records=len(g)//10,histories=len(g),scores=len(g)*4,bridge_scores=len(delta),
            max_AP_delta_pp=max(delta),changed_std_masks=0,unique_naive_slots=len(naive)),pd.DataFrame(reuse)
def measures(g):
    ident=['track','split','source','file','H']
    clean=g[g.arm=='clean'].groupby(ident)[heads].mean().add_suffix('_clean')
    obs=g[g.arm!='clean'].groupby(ident+['morph','arm'])[heads].mean().unstack()
    obs.columns=['_'.join(u) for u in obs.columns]
    a=obs.join(clean,on=ident,validate='many_to_one').reset_index()
    for h in heads:
        a[h+'_gap']=a[h+'_CS']-a[h+'_ES']
        if h=='dirty':continue
        a[h+'_reduction']=a.dirty_gap-a[h+'_gap']
        for arm in ['clean','ES','CS','naive']:
            a[h+'_net_'+arm]=a[h+'_'+arm]-a['dirty_'+arm]
            if arm!='clean':
                a[h+'_G_'+arm]=a[h+'_net_'+arm]-a[h+'_net_clean']
        np.testing.assert_allclose(a[h+'_G_ES']-a[h+'_G_CS'],a[h+'_reduction'],atol=1e-9)
    a['ES_over_naive']=a.dirty_ES-a.dirty_naive
    a['margin_naive']=a.a_naive-a.std_naive
    a['margin_ES']=a.a_ES-a.std_ES
    a['margin_change']=a.margin_ES-a.margin_naive
    cols=[c for c in a if c not in ident+['morph']]
    a=a.sort_values(keys+['source','file']).reset_index(drop=True)
    q=pd.read_csv(prev/'B_targets_scored.csv').query("rate==20").sort_values(keys+['source','file'])
    assert a.file.tolist()==q.file.tolist()
    for x,y in [('dirty_gap','gap'),('std_reduction','reduction'),('std_gap','std_gap')]:
        np.testing.assert_allclose(a[x],q[y],atol=1e-8,rtol=0)
    rows=[];restr=[]
    for cell,v in a.groupby(keys):
        label=dict(zip(keys,cell))
        for wt in ['file','source']:
            for r in effect(v,cols,wt):rows.append(dict(**label,**r))
        for r in effect(v[v.H>=960],['a_net_ES','a_net_CS','a_G_CS'],'file'):restr.append(dict(**label,**r))
    effects=pd.DataFrame(rows)
    idx=effects.contrast=='margin_change'
    effects.loc[idx,'holm_margin18']=effects[idx].groupby('weight').p.transform(holm)
    full=effects.query("weight=='file'").pivot(index=keys,columns='contrast',values='mean')
    masks=effects.query("weight=='file' and contrast in ['margin_naive','margin_ES','margin_change']")
    v=masks.pivot(index=keys,columns='contrast',values=['mean','lo','hi'])
    v.columns=[h+'_'+j for h,j in v.columns]
    v['reversal']=v.mean_margin_naive*v.mean_margin_ES<0
    v['near_tie']=np.minimum(abs(v.mean_margin_naive),abs(v.mean_margin_ES))<0.5
    v['both_exclude_zero']=(v.lo_margin_naive*v.hi_margin_naive>0)&(v.lo_margin_ES*v.hi_margin_ES>0)
    v['change_excludes_zero']=v.lo_margin_change*v.hi_margin_change>0
    v['holm18_change']=masks.query("contrast=='margin_change'").set_index(keys).holm_margin18
    rev=v[v.reversal]
    print('reversals',len(rev),'near-tie',rev.near_tie.sum(),'both intervals',rev.both_exclude_zero.sum(),
          'changes',rev.change_excludes_zero.sum(),'Holm',(rev.holm18_change<.05).sum())
    print(rev[['mean_margin_ES','mean_margin_naive']].agg(['min','max']).round(4).to_string())
    print('Dirty loss range',full.ES_over_naive.min(),full.ES_over_naive.max())
    print('3a net CS, net ES, G_CS, G_CS>0 & net_CS<0',(full.a_net_CS>0).sum(),(full.a_net_ES>0).sum(),(full.a_G_CS>0).sum(),((full.a_G_CS>0)&(full.a_net_CS<0)).sum())
    print('3a positive CS by source',sum(effects.query("weight=='source' and contrast=='a_net_CS'")['mean']>0))
    print('3a abs gap narrows / both lower',sum(abs(full.a_gap)<abs(full.dirty_gap)),sum((abs(full.a_gap)<abs(full.dirty_gap))&(full.a_net_ES<0)&(full.a_net_CS<0)))
    print('std net CS and ES positive',(full.std_net_CS>0).sum(),(full.std_net_ES>0).sum())
    print('3a long histories below',pd.DataFrame(restr).groupby('contrast')['mean'].apply(lambda x:sum(x<0)).to_dict())
    print('R1-M M1',full.loc[('R1','M','M1'),['a_net_clean','a_net_ES','a_net_CS','a_G_CS']].to_dict())
    med=full.groupby('morph').median()
    for h in ('a','std'):
        print(med[[h+'_net_clean',h+'_net_ES',h+'_net_CS',h+'_G_ES',h+'_G_CS','dirty_gap',h+'_gap']].round(3).to_string())
    save(out/'paired_seeds.csv',g.sort_values(['track','split','file','seed','morph','arm']))
    save(out/'paired_files.csv',a)
    src=a.groupby(keys+['source'])
    save(out/'paired_sources.csv',src[cols].mean().join(src.size().rename('files')).reset_index())
    save(out/'paired_effects.csv',effects)
    save(out/'paired_long.csv',restr)
    save(out/'paired_margins.csv',v.reset_index())
    save(out/'paired_medians.csv',med.reset_index())
if __name__=='__main__':
    df,checks,r=trace(['R1','R2','R3'])
    print(checks)
    print(r.groupby('arm').distinct.agg(['median',lambda s:sum(s==1)]).to_string())
    dump(out/'paired_checks.json',checks)
    save(out/'paired_reuse.csv',r)
    measures(df)

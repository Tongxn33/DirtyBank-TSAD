"""Paired differences in donor gaps for the scaling and numerical-path diagnostic."""
from review_data import *
from review_stats import *
import gzip
def compute():
    rows=[]
    for p in sorted((out/'R3_factor_runs').glob('*.json')):
        r=json.loads(p.read_text());k=r['split'],r['file']
        alt=(out/'B_singleton_manifest'/(keyid(k)+'.json.gz')).is_file()
        old=json.loads(gzip.decompress((out/('B_singleton_runs' if alt else 'B_runs')/(p.name+'.gz')).read_bytes()))
        assert old['seed']==r['seed'] and old['file']==k[1]
        assert r['rule']=='singleton' and len(r['rows'])==6
        for z in r['rows']:
            ref=next(t for t in old['rows'] if t['rate']==20 and t['arm']==z['arm'] and t['morph']==z['morph'])
            assert z['history_sha256']==ref['history_sha256'] and ref['ap'][0]==z['refit_cap_mm']
            rows.append(dict(split=r['split'],file=r['file'],source=r['source'],seed=r['seed'],**z))
    x=pd.DataFrame(rows)
    assert len(x)==213*3*6 and x.file.nunique()==213
    cols=[i for i in x if i.endswith(('_mm','_direct'))]
    assert len(cols)==8
    x[cols]*=100.
    for s in ['refit','fixed']:
        x[s+'_trigger']=(x[s+'_query_values']+x[s+'_bank_rows'])>0
    x['trigger']=x.refit_trigger|x.fixed_trigger
    save(out/'R3_factor_seeds.csv',x)
    k=['split','morph','file','source','seed']
    t=x.set_index(k+['arm'])[cols]
    diff=t.xs('CS',level='arm')-t.xs('ES',level='arm')
    diff=diff.join(x.groupby(k).trigger.any()).reset_index()
    # Positive scale effect = larger CS-ES gap after refitting.
    for ker in ['mm','direct']:
        diff['scale_'+ker]=diff['refit_cap_'+ker]-diff['fixed_cap_'+ker]
    for s in ['refit','fixed']:
        diff['kernel_'+s]=diff[s+'_cap_mm']-diff[s+'_cap_direct']
        for ker in ['mm','direct']:
            diff['cap_'+s+'_'+ker]=diff[s+'_cap_'+ker]-diff[s+'_uncap_'+ker]
    diff['interaction']=diff.scale_mm-diff.scale_direct
    diff['joint_change']=diff.refit_cap_mm-diff.fixed_uncap_direct
    cols=[i for i in diff.columns if i not in k+['trigger']]
    f=diff.groupby(k[:-1],as_index=False)[cols].mean().merge(diff.groupby(k[:-1],as_index=False).trigger.any(),on=k[:-1],validate='one_to_one')
    save(out/'R3_factor_files.csv',f)
    stats=[]
    for (sp,m),v in f.groupby(['split','morph']):
        for subset,w in [('all',v),('any_cap',v[v.trigger])]:
            if not len(w):continue
            for weight in ['file','source']:
                for row in effect(w,cols,weight):
                    stats.append(dict(split=sp,morph=m,subset=subset,**row))
    st=pd.DataFrame(stats)
    save(out/'R3_factor_effects.csv',st)
    print('AP effects in percentage points. Changes are paired.')
    print(st.query("subset=='all' and weight=='file'").pivot(index='contrast',columns=['split','morph'],values='mean').round(5).to_string())
    print(st.query("subset=='all' and weight=='file' and contrast=='scale_mm'")[['split','morph','mean','lo','hi']].to_string(index=False))
    print(x.groupby('split')[['refit_trigger','fixed_trigger','trigger']].sum())
if __name__=='__main__':compute()

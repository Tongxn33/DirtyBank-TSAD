"""Direct paired contrasts on held-out suffixes. Each sensitivity has a separate family."""
from review_data import *
from review_stats import *
def test(g,h,unit):
    keys=g.groupby('source',sort=True)[h]
    values=keys.sum() if unit=='file' else keys.mean()
    x=values.to_numpy()
    w=1-2*((np.arange(1<<len(x))[:,None]>>np.arange(len(x)))&1)
    stat=np.abs(w@x)
    return (stat>=abs(x.sum())-1e-9).mean()
def rerun(folder):
    z=pd.read_csv(folder/'B_targets_scored.csv')
    assert len(z)==213*2*9
    cols=['track','split','morph','file','source']
    k=cols[:3]
    p=z.pivot(index=cols,columns='rate',values=['gap','bank_pct_ES','reduction'])
    p.columns=[str(x)+str(y) for x,y in p.columns];p=p.reset_index()
    p['increase']=p.gap20-p.gap5
    old=tab('final/paired/targets.csv')[cols+['AP_delta','3b-std_reduction']]
    q=p.merge(old,on=cols,validate='one_to_one')
    assert len(q)==1917
    q['gap_shift']=q.gap20-q.AP_delta
    q['reduction_shift']=q.reduction20-q['3b-std_reduction']
    cells=[];limits=[];sens=[]
    for _,v in q.groupby(k):
        meta=dict(zip(k,_))
        for unit in ['file','source']:
            for obj in effect(v,['gap_shift','reduction_shift','increase'],unit):
                sens.append(dict(**meta,**obj))
        for label,data in [('under25at5',v[v.bank_pct_ES5<25]),('under50at5',v[v.bank_pct_ES5<50]),
                           ('under50both',v[(v.bank_pct_ES5<50)&(v.bank_pct_ES20<50)])]:
            if not len(data):continue
            for row in effect(data,['gap5','gap20','increase'],'file'):
                limits.append(dict(**meta,group=label,**row))
    for keys,v in z.groupby(k+['rate']):
        meta=dict(zip(k+['rate'],keys))
        for unit in ['file','source']:
            sel=['gap','reduction']+(['strict_gap','strict_change'] if keys[3]==20 else [])
            for rec in effect(v,sel,unit):
                cells.append(dict(**meta,**rec,p_flip=test(v,rec['contrast'],unit)))
    h=pd.DataFrame(cells)
    g=h.groupby(['contrast','rate','weight']); assert g.size().eq(18).all()
    h['holm18']=g.p.transform(holm);h['holm18_flip']=g.p_flip.transform(holm)
    save(folder/'B_tests.csv',h)
    save(folder/'B_paired_low.csv',limits)
    save(folder/'B_rate_and_archive.csv',sens)
    print(folder.name)
    print(h.query("weight=='file'").groupby(['contrast','rate']).agg({'mean':['min','max',lambda a:sum(a>0)],'lo':lambda a:sum(a>0),'holm18':lambda a:sum(a<.05),'holm18_flip':lambda a:sum(a<.05)}).round(4).to_string())
    a=pd.read_csv(folder/'B_controls.csv')
    sel=a[(a.contrast.isin(['std_block','std_total','std_net'])) & (a.rate>0)].copy()
    grp=sel.groupby(['rate','arm','contrast','weight'])
    assert grp.size().eq(18).all()
    sel['holm18']=grp.p.transform(holm)
    save(folder/'B_control_tests.csv',sel)
    print(sel.query("weight=='file'").groupby(['rate','arm','contrast']).agg({'mean':['min','max',lambda a:sum(a>0)],'lo':lambda a:sum(a>0),'holm18':lambda a:sum(a<.05)}).round(4).to_string())
if __name__=='__main__':
    for folder in [out,out/'singleton_first']:rerun(folder)

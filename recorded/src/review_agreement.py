"""Describe differences from earlier exports. No V1 scores enter the new table."""
from review_data import *
import sys
from final_batch import BASE,ALIASES,D,A,STD,O,TRAD
from review_stats import save
methods=['ok10','ok20','event3','event5','trim','rankmed','wkm','lof','dirty','a','std','oracle','skip']
def run(partial=False):
    t=[]
    for name,loc in BASE.items():
        for sp in ['U','M']:
            f=tab(loc.format(sp+'_Eva')).set_index('file')
            for fn in f.index:
                ds=[out/'A_metrics'/('A_'+name[:2]+'_'+str(sd)+'_'+keyid((sp,fn))+'.json') for sd in ([2027,2028,2029] if name.startswith('R1') else [2027])]
                if not all(d.exists() for d in ds):continue
                s=[json.loads(d.read_text()) for d in ds]
                for m,h in zip(methods,[*TRAD,D,A,STD,O,'order_k_known_rho']):
                    h=ALIASES.get(h,h)
                    for mt,q in [('AP','AP'),('VUS','VUS_PR')]:
                        if h+'_'+mt not in f.columns:continue
                        old=f.loc[fn,h+'_'+mt]*100
                        new=np.mean([d[m][q] for d in s])*100
                        t.append(dict(file=fn,track=name[:2]+'-'+sp,metric=mt,method=m,old=old,new=new,diff=new-old))
    z=pd.DataFrame(t)
    rows=[]
    for k,g in z.groupby(['track','metric','method']):
        x=g['diff'];u=x.abs()
        rows.append(dict(track=k[0],metric=k[1],method=k[2],n=len(g),mean=x.mean(),mae=u.mean(),median=u.median(),p95=u.quantile(.95),max=u.max(),
                       max_file=g.loc[u.idxmax(),'file']))
    if partial:
        print(pd.DataFrame(rows).query("metric=='AP' and method in ['dirty','oracle','std','a','wkm']").drop(columns='max_file').round(7).to_string(index=False))
    else:
        assert z[['file','track']].drop_duplicates().shape[0]==1209
        save(out/'A_V1_agreement.csv',rows);save(out/'A_V1_drift.csv',t)
if __name__=='__main__':run('partial' in sys.argv)

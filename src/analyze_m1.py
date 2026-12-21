"""Recreate M1 measurements by seed, file and source with paired intervals."""
from m1_plan import *
import pandas as pd
from review_stats import effect,save
out=Path(os.environ['OUT_TABLES'])
out.mkdir(exist_ok=True,parents=True)
def main():
    baseline=pd.read_csv(prev/'B_seeds.csv').query("track=='R3' and rate==0 and arm=='clean'").set_index(['file','split','seed']).dirty
    assert len(baseline)==639 and baseline.index.is_unique
    rows=[];check=[];nclip=0
    for k,sd in tasks():
        p=dest/(ident(k,sd)+'.json')
        z=json.loads(p.read_text())
        assert all(z[key]==v for key,v in choose(k,sd).items())
        assert z['raw_sha256']==meta[k]['sha256']
        x={i:z[i] for i in ('split','source','file','seed','ratio_before','ratio_after')}
        old=gz(prev/'B_runs'/(ident(k,sd)+'.json.gz'))
        check2=json.loads((prev/'R3_factor_runs'/(ident(k,sd)+'.json')).read_text())
        x.update(same_tile_before=int(z['original'][0]['tiled']==z['original'][1]['tiled']),
                 same_tile_after=int(z['paired'][0]['tiled']==z['paired'][1]['tiled']))
        x['clean']=float(baseline.loc[k[1],k[0],sd])
        signed={}
        assert 1<=len(z['similarity_ref_starts'])<=256 and 1<=len(z['similarity_query_starts'])<=256
        for u in z['results']:
            m=u['mode'];a=u['arm']
            if m=='original':
                f=next(v for v in old['rows'] if v['morph']=='M1' and v['arm']==a and v['rate']==20)
                assert f['history_sha256']==u['history_sha256']
                h=next(v for v in check2['rows'] if v['morph']=='M1' and v['arm']==a)
                if h['history_sha256']==u['history_sha256']:
                    check.append(abs(u['ap']-h['fixed_cap_mm'])*100)
            if m=='rms':nclip+=int(u['rms']==0)
            assert (m,a) not in signed and 0<=u['ap']<=1 and abs(u['similarity'])<=1.0001
            signed[m,a]=u
        for m in ['original','matched','rms']:
            es,cs=signed[m,'ES'],signed[m,'CS']
            for a in ('ES','CS'):
                obs=signed[m,a]
                x[m+'_'+a]=100*obs['ap'];x[m+'_cos_'+a]=obs['similarity']
                x[m+'_loss_'+a]=x['clean']-x[m+'_'+a]
            x[m+'_gap']=100*(cs['ap']-es['ap'])
            x[m+'_sim']=es['similarity']-cs['similarity']
        x.update(matching_change=x['matched_gap']-x['original_gap'],rms_change=x['rms_gap']-x['matched_gap'],
                 joint_change=x['rms_gap']-x['original_gap'],within2=int(x['ratio_after']<=2))
        rows.append(x)
    df=pd.DataFrame(rows)
    assert len(df)==639 and not df.duplicated(['split','file','seed']).any()
    save(out/'M1_seeds.csv',df)
    keys=['split','source','file'];g=df.groupby(keys)
    assert g.size().eq(3).all() and len(g)==213
    files=g.mean(numeric_only=True).drop(columns='seed')
    files['within2']=g.within2.min()
    files=files.reset_index()
    save(out/'M1_files.csv',files)
    cols=['original_gap','matched_gap','rms_gap','matching_change','rms_change','joint_change','original_sim','matched_sim','rms_sim']
    cols+=['clean']+[m+'_loss_'+a for m in ('original','matched','rms') for a in ('ES','CS')]
    save(out/'M1_sources.csv',files.groupby(['split','source'])[cols].mean().join(files.groupby(['split','source']).size().rename('files')).reset_index())
    stats=[];rel=[];info=[]
    for sp,v in files.groupby('split'):
        raw=df[df.split==sp]
        info.append(dict(split=sp,files=len(v),n=len(raw),ratio_before=raw.ratio_before.median(),
                        ratio_after=raw.ratio_after.median(),within2_all=int(v.within2.sum()),
                        same_tile_before=int(raw.same_tile_before.sum()),same_tile_after=int(raw.same_tile_after.sum())))
        for label,sub in [('all',v),('ratio_le2_all_seeds',v[v.within2==1])]:
            for wt in ['file','source']:
                for r in effect(sub,cols,wt):stats.append(dict(split=sp,subset=label,**r))
        for m in ['original','matched','rms']:
            for cond,sub in [('ES_closer',v[v[m+'_sim']>0]),('other',v[v[m+'_sim']<=0])]:
                if not len(sub):continue
                g1=next(effect(sub,[m+'_gap'],'file'))
                rel.append(dict(split=sp,mode=m,cosine_group=cond,**g1))
    print('Identical-history checks',len(check),'max AP error in pp',max(check),'zero RMS',nclip)
    print(pd.DataFrame(info).to_string(index=False))
    ss=pd.DataFrame(stats)
    print(ss.query('weight=="file" and subset=="all"')[['split','contrast','mean','lo','hi','loso_min']].round(5).to_string(index=False))
    print(pd.DataFrame(rel)[['split','mode','cosine_group','files','sources','mean','lo','hi']].round(3).to_string(index=False))
    save(out/'M1_effects.csv',ss);save(out/'M1_similarity.csv',rel);save(out/'M1_coverage.csv',info)
    dump(out/'M1_checks.json',dict(total=len(rows)*6,same_input_checks=len(check),max_delta_pp=max(check),zero_rms=nclip))
if __name__=='__main__':main()

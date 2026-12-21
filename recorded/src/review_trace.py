"""Document the revised paired-slot reconstruction separately from the logged new experiments."""
from review_pool_stats import *
from functools import lru_cache
@lru_cache(maxsize=2)
def hbs(sp):
    return json.loads((out/f'HB_prefix_{sp}.json').read_text())
@lru_cache(maxsize=25)
def values(k):
    return load(records[k])[0]
def check_wave(k,draws):
    # Replay only the ten U files on which the restrictions differ. This also
    # checks exact donor-prefix scaling against V1 before changing the pool.
    from task2_b2_paano_complete import splice_smooth
    loc,sc=[np.array(z)[None,:] for z in hbs(k[0])[k[1]]]
    x=values(k)[:records[k]['nominal_tr_index']].copy()
    a=x.copy();b=x.copy();mark=np.zeros(len(x),dtype=np.int64)
    for z in draws:
        fn=z['donor_file']
        donor=values((k[0],fn))[z['event_start']:z['event_stop']]
        l,s=[np.array(a)[None,:] for a in hbs(k[0])[fn]]
        seg=(donor-l)/s
        n=z['stop']-z['start'];idx=z['offset']+np.arange(n)
        if z['tiled']:
            phase=idx%(2*len(seg));idx=np.minimum(phase,2*len(seg)-1-phase)
        for prefix,w in [(a,seg),(b,np.clip(seg,-50,50))]:
            snip=loc+z['amplitude']*((loc+w*sc)[idx]-loc)
            splice_smooth(prefix,mark,z['start'],snip)
    return int(np.any(np.abs(a-b)[mark>0]>1.e-10))
def trace():
    old=pd.read_csv(base/'results/evidence/injection_slots.csv',float_precision='round_trip')
    draws=pd.read_csv(out/'B_peer_draws.csv',float_precision='round_trip')
    draws=draws[draws.rule=='singleton'].drop(columns=['rule','suffix_overlap'])
    assert len(draws)==13419
    modes=old.donor_mode.unique()
    draws['donor_mode']=next(v for v in modes if v.startswith('Cross'))
    draws['split']=draws.split+'_Eva'
    draws['morph']=draws.morph.map({m[:2]:m for m in old.morph.unique()})
    keys=['split','file','seed','morph','donor_mode','slot']
    z=old.set_index(keys)
    v=draws.set_index(keys)
    z.loc[v.index,v.columns]=v
    assert len(z)==40257 and not z.index.duplicated().any()
    z.reset_index()[old.columns].to_csv(out/'B_reconstructed_slots.csv',index=False,float_format='%.17g')
    clipping=tab('revision/locked_clipping.csv').set_index(['split','file'])
    for k in cohortB():
        if not (extra/(keyid(k)+'.json.gz')).exists():continue
        def count(man):return sum(check_wave(k,r['arms']['CS']) for r in man['rows'] if r['rate']==20)
        idx=(k[0]+'_Eva',k[1])
        assert int(clipping.loc[idx,'cells_changed'])==count(plan(k))
        c=count(load_alt(k));clipping.loc[idx,['cells_changed','ever_clipped']]=[c,int(c>0)]
    save(out/'B_reconstructed_clipping.csv',clipping.reset_index())
def stats_rebuilt():
    old=tab('final/paired/targets.csv')
    flags=pd.read_csv(out/'B_reconstructed_clipping.csv')
    flags['split']=flags.split.str[0]
    slot=pd.read_csv(out/'B_peer_reconstructions.csv').query("rule=='singleton'")
    f=slot.groupby(['split','file','morph'],as_index=False)[['ES_reflected','CS_reflected']].sum()
    x=old.merge(f,on=['split','file','morph'],validate='many_to_one').merge(flags,on=['split','file'],validate='many_to_one')
    assert len(x)==1917
    rows=[]
    for cell,v in x.groupby(['track','split','morph']):
        for subset,w in [('unclipped',v[v.ever_clipped==0]),
                         ('no_reflection',v[v.ES_reflected+v.CS_reflected==0]),
                         ('both_reflected',v[(v.ES_reflected==3)&(v.CS_reflected==3)]),
                         ('no_exathlon',v[v.source!='Exathlon'])]:
            if not len(w):continue
            for r in effect(w,['AP_delta','3b-std_reduction'],'file'):
                rows.append(dict(track=cell[0],split=cell[1],morph=cell[2],subset=subset,**r))
    f=pd.DataFrame(rows)
    save(out/'B_reconstructed_subsets.csv',f)
    print(f[f.contrast=='AP_delta'].groupby(['subset','morph']).agg({'mean':['min','max'],'files':lambda x:sum(x)//3,'sources':'min'}))
if __name__=='__main__':
    if 'archive' not in sys.argv:trace()
    stats_rebuilt()

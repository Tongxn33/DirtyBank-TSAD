"""Freeze paired placement, waveform draws and a suffix-disjoint candidate pool before scoring."""
from review_data import *
from evidence_injections import Event,select,pools,exposure,sample_burst_schedule,stable_file_hash,MORPHS,SEEDS
from collections import defaultdict
from task3_r3_protoA_and_scalers import fit_scaler
import gzip
import math
dest=out/'B_manifest'
dest.mkdir(exist_ok=True)
def encode(x):
    return gzip.compress(json.dumps(x,default=lambda a:a.item(),separators=(',',':'),allow_nan=False).encode(),mtime=0)
def read_plan(k):
    return json.loads(gzip.decompress((dest/(keyid(k)+'.json.gz')).read_bytes()))
def allowed(e,cut):
    return e.stop<=cut.get(e.file,math.inf)
def strictdraws(peer,slots,draws,cut,seed):
    # Maximal coupling. Keep any valid original draw, else draw uniformly from the
    # restricted pool after applying the original length preference and fallback.
    valid=[e for e in peer if allowed(e,cut)]
    assert valid
    repl=list(select(valid,slots,seed))
    output=[]
    for i,(st,n) in enumerate(slots):
        z=draws[i]
        r=dict(repl[i])
        if z['event_stop']<=cut.get(z['donor_file'],math.inf):
            cand=[e for e in valid if e.stop-e.start>=min(8,n)] or valid
            ix=cand.index(Event(z['donor_file'],z['event_start'],z['event_stop']))
            r=dict(z,candidates=len(cand),draw=ix,replaced=0)
        else:
            r.update(amplitude=z['amplitude'],replaced=1)
        assert r['event_stop']<=cut.get(r['donor_file'],math.inf)
        output.append(r)
    return output
def main():
    orig=tab("evidence/injection_cells.csv")
    ev=tab('evidence/injection_events.csv')
    fi=tab('evidence/injection_files.csv')
    origslots=tab('evidence/injection_slots.csv')
    check=defaultdict(list)
    for z in origslots.itertuples():
        if z.donor_mode.startswith('Naive'):continue
        label='ES' if z.donor_mode.startswith('Event') else 'CS'
        check[(z.split,z.file,z.seed,z.morph,label)].append(z)
    total=n_changed=n_old=0
    meta=[]
    for sp in ['U_Eva','M_Eva']:
        recs=[r for k,r in records.items() if k[0]==sp[0]]
        local,bygroup,targets=pools(sp,recs,fi[fi.split==sp].copy(),ev[ev.split==sp])
        cuts=orig[orig.split==sp].set_index('file').eval_start.to_dict()
        assert set(cuts)==targets
        safe=[dict(file=e.file,start=e.start,stop=e.stop) for f in local for e in local[f] if allowed(e,cuts)]
        pd.DataFrame(safe).to_csv(out/f'strict_pool_{sp[0]}.csv',index=False)
        allsc={}
        for f in local:
            rec=records[sp[0],f]
            X,_=load(rec)
            v,s=fit_scaler(X[:rec['nominal_tr_index']],'HighBreakdown')
            allsc[f]=[v.ravel().tolist(),s.ravel().tolist()]
        dump(out/f'HB_prefix_{sp[0]}.json',allsc)
        for name in sorted(targets):
            k=(sp[0],name); r=records[k]; h=r['nominal_tr_index']
            es=local[name][:len(local[name])//2]
            peers=[e for e in bygroup[r['source_group'],r['channels']] if records[sp[0],e.file]['sha256']!=r['sha256']]
            assert all(allowed(e,cuts) for e in es)
            rows=[]
            for sd in SEEDS:
                for im,m in enumerate(MORPHS):
                    base_seed=sd*100003+stable_file_hash(name)+im*97
                    for rate in [5,20,2,10]:
                        slots=sample_burst_schedule(h,rate/100,m,np.random.default_rng(base_seed+11))
                        mask,e=exposure(h,slots)
                        esdraw=list(select(es,slots,base_seed+701))
                        csdraw=list(select(peers,slots,base_seed+702))
                        arms={'ES':esdraw,'CS':csdraw}
                        if rate==20:
                            for d,draws in arms.items():
                                past=check[sp,name,sd,m,d]
                                assert len(past)==len(draws)
                                for a,z in zip(draws,past):
                                    for col,val in a.items():
                                        if col=='amplitude':assert abs(val-z.amplitude)<1e-14
                                        else:assert val==getattr(z,col),(z,val)
                                    n_old+=1
                            arms['DS']=strictdraws(peers,slots,csdraw,cuts,base_seed+1702)
                            n_changed+=sum(x['replaced'] for x in arms['DS'])
                        rows.append(dict(seed=sd,morph=m[:2],rate=rate,position_seed=base_seed+11,
                                 ESseed=base_seed+701,CSseed=base_seed+702,redraw_seed=base_seed+1702,arms=arms,**e))
            obj=dict(file=name,split=sp[0],source=r['source_group'],H=h,cut=cuts[name],T=r['length'],starts=starts(h).tolist(),
                cs_pool=len(peers),strict_pool=sum(allowed(e,cuts) for e in peers),es_pool=len(es),rows=rows)
            atomic(dest/(keyid(k)+'.json.gz'),encode(obj))
            meta.append({key:v for key,v in obj.items() if key not in ['starts','rows']})
            total+=1
            if total%20==0:print('done',total,flush=True)
    assert (total,n_old,n_changed)==(213,26838,5721)
    pd.DataFrame(meta).to_csv(out/'B_targets.csv',index=False)
    print('verified',total,n_old,n_changed)
if __name__=='__main__':main()

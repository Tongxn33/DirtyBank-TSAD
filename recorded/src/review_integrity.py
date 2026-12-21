"""Independent checks on exported starts, pruning masks, seeds, fitted states and disjointness."""
from review_pool_stats import load_alt,plan
from review_data import *
from functools import lru_cache
from collections import Counter
import gzip,sys
seeds=(2027,2028,2029)
def validate_plan():
    cuts={(r.split,r.file):r.cut for r in pd.read_csv(out/'B_targets.csv').itertuples()}
    assert set(cuts)==set(cohortB())
    ends={records[k]['sha256']:lim for k,lim in cuts.items()}
    assert len(ends)==213
    events={(r.split[0],r.file,r.start,r.stop) for r in tab('evidence/injection_events.csv').itertuples()}
    safe={(s,r.file,r.start,r.stop) for s in ['U','M'] for r in pd.read_csv(out/f'strict_pool_{s}.csv').itertuples()}
    assert safe=={e for e in events if e[-1]<=ends.get(records[e[:2]]['sha256'],float('inf'))}
    for name,fn,n in [('digest',plan,5721),('singleton',load_alt,5873)]:
        replacements=0;targets=set();count=0
        for k in cohortB():
            f=fn(k);r=records[k]
            assert f['cut']==cuts[k] and f['T']==r['length'] and f['H']==r['nominal_tr_index']
            assert np.array_equal(f['starts'],starts(f['H']))
            assert len(f['rows'])==36 and len(set((z['seed'],z['morph'],z['rate']) for z in f['rows']))==36
            for z in f['rows']:
                a=z['arms']
                assert set(a)==({'CS','ES','DS'} if z['rate']==20 else {'CS','ES'})
                slot=[(v['start'],v['stop']) for v in a['ES']]
                assert len(slot)==dict(M1=1,M2=4,M3=16)[z['morph']]
                for arm,draws in a.items():
                    assert [(v['start'],v['stop']) for v in draws]==slot
                    for i,v in enumerate(draws):
                        event=(k[0],v['donor_file'],v['event_start'],v['event_stop'])
                        assert event in events
                        if arm=='ES':
                            assert event[:2]==k and event in safe
                            continue
                        peer=records[event[:2]]
                        assert peer['sha256']!=r['sha256'] and peer['source_group']==r['source_group'] and peer['channels']==r['channels']
                        if arm=='DS':
                            count+=1
                            orig=a['CS'][i]
                            assert event in safe and v['amplitude']==orig['amplitude']
                            flag=int((k[0],orig['donor_file'],orig['event_start'],orig['event_stop']) not in safe)
                            assert flag==v['replaced']
                            if not flag:
                                assert all(v[h]==orig[h] for h in ['donor_file','event_start','event_stop','offset','tiled'])
                            else:
                                replacements+=1;targets.add(k)
        assert replacements==n and count==13419 and len(targets)==210
        print(name, 'strict assignments checked',count,'redraws',replacements,flush=True)
@lru_cache(maxsize=3)
def ranks(key,n):
    a=np.random.default_rng(key).random((5,n))
    edges=np.linspace(0,n,9,dtype=np.int64)
    blocks=[[int(i),int(j)] for i,j in zip(edges,edges[1:])]
    def order(u):return np.argsort(np.argsort(u,axis=1),axis=1).astype(np.uint16)
    return blocks,order(a),[order(a[:,l:h]) for l,h in blocks]
def masks():
    checked=0;matches=0
    for k in cohortB():
        for sd in seeds:
            rnd=sd*100003+int(hashlib.sha256(k[1].encode()).hexdigest()[:8],16)%99991+8111
            for folder,fn in [('B_runs',plan),('B_singleton_runs',load_alt)]:
                if folder=='B_singleton_runs' and not (out/'B_singleton_manifest'/(keyid(k)+'.json.gz')).is_file():continue
                meta=fn(k);n=len(meta['starts'])
                blocks,rank,border=ranks(rnd,n)
                for t in ('R1','R2','R3'):
                    name=f'B_{t}_{sd}_'+keyid(k)
                    z=json.loads(gzip.decompress((out/folder/(name+'.json.gz')).read_bytes()))
                    fit=None if t=='R3' else 'B_'+t+'_'+str(sd if t=='R1' else 2027)+'_'+keyid(k)
                    assert z['fit_id']==fit and z['block8']==blocks and z['ctrl_seed']==rnd
                    assert z['metric']==('chord' if t=='R1' else 'Euclidean/GEMM')
                    assert z['stride']==(16 if t=='R2' else 1) and z['history']==[0,meta['H']]
                    assert z['suffix']==[meta['cut'],meta['T']] and z['manifest']==keyid(k)+'.json.gz'
                    for v in z['rows']:
                        if v['arm']=='DS':continue
                        budget=v['kept']
                        by=np.array(v['by_block'])
                        want=np.hstack([a<b for a,b in zip(border,by)])
                        assert np.packbits(want,axis=1).tobytes().hex()==''.join(v['masks'][1:6])
                        assert np.packbits(rank<budget,axis=1).tobytes().hex()==''.join(v['masks'][6:])
                        checked+=10;matches+=1
    assert matches==2007*13
    print('Independent masks reproduced',checked,flush=True)
def configs():
    v=json.loads((out/'data_verified.json').read_text())
    assert len(v)==len(records)==530 and all(v[keyid(k)]==r['sha256'] for k,r in records.items())
    n=0
    for d,cohort in [('A',cohortA()),('B',cohortB())]:
        for k in cohort:
            for t in ('R1','R2'):
                for sd in seeds if t=='R1' else [2027]:
                    name=f'{d}_{t}_{sd}_'+keyid(k)
                    rec=json.loads((out/'staging'/(name+'.json')).read_text())
                    assert rec['seed']==sd and rec['track']==t and rec['file']==k[1] and rec['split']==k[0]
                    assert rec['raw_digest']==records[k]['sha256'] and len(rec['checkpoint'])==64
                    n+=1
    assert n==2464
    print('Verified stored fit/embedding records',n,flush=True)
if __name__=='__main__':
    validate_plan()
    if 'plans' not in sys.argv:configs();masks()

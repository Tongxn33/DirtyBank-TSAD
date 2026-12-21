"""M1 duration match with a common relative phase and amplitude. No scoring or query inputs."""
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import os,json,hashlib,math,csv,gzip,numpy as np
base=Path(os.environ['DIRTYBANK_BASE'])
prev=Path(os.environ['PRIOR_ROOT'])/'results/revision2'
dest=Path(os.environ['DIRECTORY_M1'])
def digest(z):return hashlib.sha256(z).hexdigest()
def gz(f):return json.loads(gzip.decompress(f.read_bytes()))
def read(f):
    with open(f) as fp:return list(csv.DictReader(fp))
def dump(p,x):
    t=p.with_suffix('.'+str(os.getpid())+'.part')
    t.write_text(json.dumps(x,allow_nan=False,ensure_ascii=False,separators=(',',':')))
    t.replace(p)
meta={(s[0],r['file']):r for s,a in json.loads((base/'data/CLEAN_MANIFEST.json').read_text())['splits'].items() if s.endswith('_Eva') for r in a}
def group(k):
    r=meta[k]
    return (k[0],r['source_group'],r['channels'])
events=defaultdict(list)
for r in read(base/'results/evidence/injection_events.csv'):
    k=r['split'][0],r['file']
    events[group(k)].append((k[1],int(r['start']),int(r['stop'])))
def stem(k):return k[0]+'_'+Path(k[1]).stem
@lru_cache(240)
def plan(k):return gz(prev/'B_manifest'/(stem(k)+'.json.gz'))
def ident(k,sd):return 'B_R3_'+str(sd)+'_'+stem(k)
def tasks():
    keys=[(x['split'],x['file']) for x in read(prev/'B_targets.csv')]
    assert len(keys)==len(set(keys))==213
    keys.sort(key=lambda k:-meta[k]['channels']*(meta[k]['length']-int(plan(k)['cut'])))
    return [(k,seed) for k in keys for seed in (2027,2028,2029)]
def ratio(z):
    n,m=[w['event_stop']-w['event_start'] for w in z]
    return max(n,m)/min(n,m)
def choose(k,sd):
    p=plan(k)
    row,=[v for v in p['rows'] if v['seed']==sd and v['rate']==20 and v['morph']=='M1']
    es,cs=[row['arms'][a][0] for a in ('ES','CS')]
    assert es['donor_file']==k[1] and es['event_stop']<=p['cut']
    L=es['stop']-es['start']
    peers=[r for r in events[group(k)] if meta[k[0],r[0]]['sha256']!=meta[k]['sha256']]
    assert len(peers)==p['cs_pool']
    valid=[e for e in peers if e[2]-e[1]>=min(8,L)] or peers
    assert len(valid)==cs['candidates']
    dt=es['event_stop']-es['event_start']
    loss=np.abs(np.log(np.array([e[2]-e[1] for e in valid])/dt))
    top=np.flatnonzero(loss<=loss.min()+1e-14)
    rngseed=sd*100003+int(digest(k[1].encode())[:8],16)%99991+46009
    rng=np.random.default_rng(rngseed)
    j=int(rng.choice(top));u=float(rng.random())
    draws=[]
    for file,a,b in [(k[1],es['event_start'],es['event_stop']),valid[j]]:
        n=b-a;til=int(n<L)
        steps=(2*n if n>1 else 1) if til else (n-L+1)
        draws.append(dict(donor_file=file,event_start=a,event_stop=b,start=es['start'],stop=es['stop'],
                          offset=int(u*steps),tiled=til,amplitude=es['amplitude']))
    assert ratio(draws)<=ratio([es,cs])+1e-9
    return dict(seed=sd,file=k[1],split=k[0],source=p['source'],plan_seed=rngseed,phase=u,peer_index=j,
           pool=len(valid),ties=len(top),original=[es,cs],paired=draws,ratio_before=ratio([es,cs]),
           ratio_after=ratio(draws),H=p['H'],cut=p['cut'],T=p['T'],starts=p['starts'])
if __name__=='__main__':
    tasks_=tasks()
    rows=[choose(*job) for job in tasks_]
    print('Number of target-seeds',len(rows))
    for r in ['ratio_before','ratio_after']:
        print(r,np.percentile([v[r] for v in rows],[25,50,75,100]))

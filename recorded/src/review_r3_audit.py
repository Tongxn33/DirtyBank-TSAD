"""Probe numerical drift on a single paired U example without changing the export."""
from review_B import *
from stage4_exp_A1_leakage_isolation import score_and_hit_rate,inject_with_locked_schedule
from sklearn.metrics import average_precision_score
import gzip
def run():
    tag='torch'+torch.__version__.split('+')[0]
    k=next(k for k in cohortB() if k[0]=='U' and k[1].startswith('828_'))
    x,y,q,v,_,_=unit('B',k)
    s=starts(len(x));n=len(v)-95;ev=np.arange(n)
    plan=read_plan(k)
    old=tab('stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv')
    old=old[(old.backbone=='r3_raw')&(old.file==k[1])&(old.seed==2029)]
    d=json.loads(gzip.decompress((report/(ident('B',k,'R3',2029)+'.json.gz')).read_bytes()))
    evs=tab('evidence/injection_events.csv')
    def waves(cap):
        vals=[]
        for e in evs[evs.split=='U_Eva'].itertuples():
            peer='U',e.file
            if records[peer]['source_group']!=records[k]['source_group'] or records[peer]['sha256']==records[k]['sha256']:continue
            loc,sc=hsc(k); mu,sig=hsc(peer)
            seg=(rdata(peer)[e.start:e.stop]-mu)/sig
            vals.append(loc+np.clip(seg,-cap,cap)*sc)
        return vals
    true=waves(50);no=waves(np.inf)
    rows=[]
    for row in plan['rows']:
        if row['rate']!=20 or row['seed']!=2029:continue
        m=row['morph']
        for arm in ['CS','ES']:
            new=next(t for t in d['rows'] if t['arm']==arm and t['rate']==20 and t['morph']==m)
            original=old[old.morph.str.startswith(m)&old.donor_mode.str.startswith(arm[0])].iloc[0]
            xd,yh=build(k,x,row['arms'][arm],arm)
            assert hashlib.sha256(np.ascontiguousarray(xd)).hexdigest()==new['history_sha256']
            other=None
            if arm=='CS':
                slots=[(v['start'],v['stop']-v['start']) for v in row['arms'][arm]]
                xd2,y2=inject_with_locked_schedule(x,true,slots,np.random.default_rng(row['CSseed']))
                assert np.array_equal(xd,xd2) and np.array_equal(yh,y2)
                other,_=inject_with_locked_schedule(x,no,slots,np.random.default_rng(row['CSseed']))
            def score(xd,kernel='R2'):
                loc,sc=fit_scaler(xd,'HighBreakdown')
                rs=flatten_windows_at(np.clip((xd-loc)/sc,-1e6,1e6).astype(np.float32),s)
                qs=flatten_windows_at(np.clip((q-loc)/sc,-1e6,1e6).astype(np.float32),ev)
                qp=(torch.from_numpy(np.ascontiguousarray(q)).to(device)-torch.from_numpy(loc).to(device))/torch.from_numpy(sc).to(device)
                qp=qp.clamp_(-1e6,1e6).float().unfold(0,96,1).contiguous().view(n,-1).mul_(1./math.sqrt(rs.shape[1]))
                assert np.array_equal(qs,qp.cpu().numpy())
                if kernel=='R2':
                    pts,_=score_and_hit_rate(rs,rs,qs,affected(yh)[s],affected(v),len(q),device)
                    return 100*average_precision_score(v,pts['dirty_3nn'])
                r=tensor(rs)
                a=np.concatenate([distances('R3',tensor(qs[j:j+2048]),r).topk(3,dim=1,largest=False).values.mean(1).cpu().numpy() for j in range(0,n,2048)])
                return 100*average_precision_score(v,dense(a,96,len(q)))
            item=dict(env=tag,placement=m,arm=arm,archived=original.dirty20_AP,supplement=new['ap'][0]*100,
                original_code=score(xd),direct=score(xd,'R3'),no_donor_clip=score(other) if other is not None else None)
            print(item,flush=True);rows.append(item)
    dump(out/('R3_audit_'+tag+'.json'),rows)
if __name__=='__main__':run()

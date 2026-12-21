"""Targeted checkpoint replay for the largest historical R1 filtered-score discrepancy."""
import review_B as r
from review_B import *
import gzip
def main():
    k=next(k for k in cohortB() if k[0]=='M' and k[1].startswith('165_'))
    name=ident('B',k,'R1',2027)+'.json.gz'
    orig=json.loads(gzip.decompress((report/name).read_bytes()))
    r.report=scratch/'outlier';r.report.mkdir(exist_ok=True)
    r.score(k,'R1',2027,r.worker_model('R1'))
    replay=json.loads(gzip.decompress((r.report/name).read_bytes()))
    before=tab('stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv')
    old=before[(before.file==k[1])&(before.seed==2027)&(before.backbone=='r1_paano')&
                before.donor_mode.str.startswith('Cross')&before.morph.str.startswith('M3')].iloc[0]
    t=next(x for x in replay['rows'] if x['arm']=='CS' and x['rate']==20 and x['morph']=='M3')
    nmask=0;delta=[];nwin=0
    for x,y in zip(orig['rows'],replay['rows']):
        assert all(x[key]==y[key] for key in ('arm','rate','morph','history_sha256'))
        nmask+=sum(a!=b for a,b in zip(x.get('masks',[]),y.get('masks',[])))
        nwin+=int(x.get('window_sha256')!=y.get('window_sha256'))
        delta.extend(100*np.abs(np.subtract(x['ap'],y['ap'])))
    rec=dict(case='R1 2027 M3 CS at 20%',file=k[1],saved_fit=orig['fit_id'],values=len(delta),
             max_pp_change=max(delta),different_window_hashes=nwin,different_masks=nmask,
             replay_dirty=100*t['ap'][0],replay_std=100*t['ap'][1],old_dirty=old.dirty20_AP,old_std=old.m3b_std_AP)
    print(rec,flush=True)
    dump(out/'R1_checkpoint_check.json',rec)
if __name__=='__main__':main()

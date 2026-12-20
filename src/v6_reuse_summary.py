"""Replay the matching plan and summarize persisted R3 M3 scores offline.

The --check mode compares every derived table without overwriting the archive.
No raw CSVs, encoders, GPU, or C++ compiler are needed for this audit.
"""
from __future__ import annotations

import argparse
import csv
import numpy as np
import pandas as pd
from v6_reuse import ARMS, META, OUT, PLAN, RESULTS_DIR, SEEDS, event, length, records

KEY = ['split', 'source', 'file', 'seed']


def schedule(jobs):
    eligibility = pd.DataFrame([info for info, arms in PLAN.values()]).sort_values(KEY)
    assert eligibility.groupby('split').file.nunique().to_dict() == {'U': 129, 'M': 84}
    assert eligibility.groupby(KEY[:-1]).size().eq(len(SEEDS)).all()
    assert eligibility.loc[eligibility.included == 1, 'possible'].eq(1).all()
    assert eligibility.included.sum() == len(jobs)
    trace = []
    for k in jobs:
        info, arms = PLAN[k]
        assert len(set(map(event, arms['matched']))) == info['es_distinct']
        used = {}
        for es, cs, matched in zip(*(arms[a] for a in ARMS)):
            assert used.setdefault(event(es), event(matched)) == event(matched)
            assert float(cs['amplitude']) == float(matched['amplitude'])
            record = {field: info[field] for field in KEY}
            record.update(slot=int(es['slot']), start=int(es['start']), stop=int(es['stop']),
                          amplitude=float(matched['amplitude']))
            for arm, row in zip(ARMS, (es, cs, matched)):
                filename, a, b = event(row)
                record.update({arm+'_file': filename, arm+'_start': a, arm+'_stop': b,
                               arm+'_offset': int(row['offset']), arm+'_tile': int(row['tiled'])})
                if arm != 'ES':
                    record[arm+'_abslog'] = abs(np.log((b-a)/length(event(es))))
            trace.append(record)
    return eligibility.reset_index(drop=True), pd.DataFrame(trace).sort_values(KEY+['slot']).reset_index(drop=True)


def controls(scores, jobs):
    """Compare the CPU controls to archived raw-window query measurements.

    Neither the CUDA distance reduction order nor its treatment of tied
    indices need be bit-identical to this CPU re-evaluation.
    """
    old = []
    for sp, filename in sorted({job[:2] for job in jobs}):
        fp = RESULTS_DIR/'revision/mech_queries'/(sp+'_'+META[sp, filename]['sha256']+'.csv')
        with fp.open() as fh:
            for r in csv.DictReader(fh):
                if r['cell'] not in ('M3_ES','M3_CS'):
                    continue
                old.append(dict(split=r['split'],source=r['source'],file=filename,
                                seed=int(r['seed']),arm=r['cell'][3:],
                                archived_ap=float(r['dirty_ap']),archived_hit=float(r['any_hit'])))
    check = []
    for arm in ('ES','CS'):
        part = scores[KEY].copy()
        part['arm'] = arm
        part['ap'] = scores[arm+'_ap']
        part['hit'] = scores[arm+'_hit']
        check.append(part)
    both = pd.concat(check).merge(pd.DataFrame(old), on=KEY+['arm'], validate='one_to_one', how='outer')
    assert len(both) == len(jobs)*2 and not both.isna().any().any()
    for col in ('ap','hit'):
        both['diff_'+col] = both[col]-both['archived_'+col]
    return both.sort_values(KEY+['arm']).reset_index(drop=True)


def derive(scores):
    for arm in ('CS','matched'):
        scores[arm+'_gap'] = scores[arm+'_ap']-scores['ES_ap']
        scores[arm+'_filtered_gap'] = scores[arm+'_std']-scores['ES_std']
        scores[arm+'_reduction'] = scores[arm+'_gap']-scores[arm+'_filtered_gap']
        scores[arm+'_excess_ES_hit'] = scores['ES_hit']-scores[arm+'_hit']
    for col in ('gap','filtered_gap','reduction','excess_ES_hit'):
        scores['change_'+col] = scores['matched_'+col]-scores['CS_'+col]
    return scores.drop(columns=['seed']).groupby(KEY[:-1],sort=True).mean().reset_index()


def bootstrap(targets):
    out=[]
    for split,group in targets.groupby('split'):
        names=group.columns[len(KEY)-1:]
        by_source=group.groupby('source',sort=True)
        means=by_source[list(names)].sum().to_numpy()
        n=by_source.size().to_numpy()
        K=len(n)
        draws=np.random.default_rng(2027).integers(K,size=(10000,K))
        boot=means[draws].sum(1)/n[draws].sum(1)[:,None]
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for i,col in enumerate(names):
            out.append(dict(split=split,n=len(group),sources=K,measure=col,
                            mean=group[col].mean(),lo=lo[i],hi=hi[i],
                            equal_source=np.mean(means[:,i]/n)))
    return pd.DataFrame(out)


def analyze(check=False):
    jobs=records()
    eligibility,trace=schedule(jobs)
    scores=pd.read_csv(OUT/'scores.csv')
    want=eligibility[eligibility.included==1][KEY]
    assert len(scores)==len(jobs)
    assert not scores.duplicated(KEY).any()
    assert set(scores.seed)==set(SEEDS)
    pd.testing.assert_frame_equal(scores.sort_values(KEY)[KEY].reset_index(drop=True),
                                  want.reset_index(drop=True))
    values=scores.drop(columns=KEY)
    assert np.isfinite(values.to_numpy()).all()
    for arm in ARMS:
        assert scores[arm+'_kept'].between(5,2048).all()
        for suffix in ('_ap','_std','_hit'):
            assert scores[arm+suffix].between(-1e-9,100+1e-9).all()
    replay=controls(scores,jobs)
    targets=derive(scores)
    estimates=bootstrap(targets)
    for name,table in [('coverage',eligibility),('assignments',trace),('controls',replay),
                       ('targets',targets),('estimates',estimates)]:
        path=OUT/(name+'.csv')
        if check:
            pd.testing.assert_frame_equal(table,pd.read_csv(path),rtol=0,atol=1e-9)
        else:
            table.to_csv(path,index=False,float_format='%.12f')
    print('R3 M3 replay, verified' if check else 'R3 M3 replay, summarized')
    print(estimates[estimates.measure.str.endswith(('gap','hit','reduction'))].round(4).to_string(index=False))
    print('Mean absolute CPU vs archived deltas',replay[['diff_ap','diff_hit']].abs().mean().to_dict())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    analyze(parser.parse_args().check)

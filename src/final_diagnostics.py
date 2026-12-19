"""Rebuild Panel 1 point AP, Table 5 crossing diagnostics and Table 3 tail checks."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from paths import CLEAN_MANIFEST, RESULTS_DIR

OUT = RESULTS_DIR / 'final' / 'diagnostics'
REV = RESULTS_DIR / 'revision'
EVIDENCE = RESULTS_DIR / 'evidence'
RATES = np.array([0, 2, 5, 10, 20])


def save(frame, stem):
    frame.to_csv(OUT / (stem + '.csv'), index=False, float_format='%.10f')


def point_ap():
    # Use the file list in Panel 1, even though scoring AP alone needs no normal window.
    keys = ['split', 'file', 'source']
    cohort = pd.read_csv(EVIDENCE / 'queries_cohort.csv')
    assert len(cohort) == 213 and not cohort.duplicated(keys).any()
    d = pd.concat([pd.read_csv(f) for f in sorted((REV/'mech_queries').glob('*.csv'))],
                  ignore_index=True)
    assert len(d) == 213 * 3 * 9 and not d.duplicated(keys+['cell', 'seed']).any()
    assert set(d.seed) == {2027, 2028, 2029} and d.track.eq('R3').all()
    d = d.merge(cohort, on=keys + ['any_n','normal_n'], how='left', validate='many_to_one')
    assert d.eligible.notna().all() and (d.eligible == (d.normal_n > 0)).all()
    d = d.loc[d.eligible].copy()
    d[['morph','donor']] = d.cell.str.split('_', expand=True)
    d = d[d.donor.isin(['ES','CS'])].copy()
    g = keys + ['morph','seed']
    assert len(d) == 210 * 3 * 3 * 2 and d.groupby(g).clean_ap.nunique().max() == 1
    np.testing.assert_allclose(d.ap_shift, d.dirty_ap-d.clean_ap, rtol=0, atol=1.51e-8)
    both = d.pivot(index=g, columns='donor', values="dirty_ap")
    assert np.isfinite(both.to_numpy()).all()
    both['difference'] = both.CS - both.ES
    files = both.groupby(level=g[:-1]).mean().reset_index()
    save(files, 'query_files')
    changes = pd.read_csv(EVIDENCE/'queries.csv').query('donor=="ES-CS"')
    summary = []
    for (sp, morph), a in files.groupby(['split','morph']):
        group = a.groupby('source').difference
        n = group.size().to_numpy()
        totals = group.sum().to_numpy()
        assert (len(a),len(n)) == {'U':(126,14),'M':(84,10)}[sp]
        picks = np.random.default_rng(2027).integers(len(n),size=(10000,len(n)))
        draws = totals[picks].sum(axis=1) / n[picks].sum(axis=1)
        lo,hi = np.percentile(draws,[2.5,97.5])
        summary.append(dict(split=sp,morph=morph,n=len(a),sources=len(n),
            ES_AP=a.ES.mean(),CS_AP=a.CS.mean(),CS_minus_ES=a.difference.mean(),
            ci_low=lo,ci_high=hi,positive_sources=int((totals>0).sum())))
    out = pd.DataFrame(summary).merge(changes.drop(columns='donor'),
        on=['split','morph','n','sources'],validate='one_to_one')
    assert len(out)==6
    save(out,'query_ap')
    print(out.iloc[:,:9].round(3).to_string(index=False))


def crossings():
    rows = []
    table = pd.read_csv(REV / 'b_table5.csv')
    for row in table.to_dict('records'):
        for method in ['3a','std']:
            y = np.array([row[f'{method}_d{r}_AP'] for r in RATES])
            assert np.isfinite(y).all()
            nonnegative = np.flatnonzero(y>=0)
            first = nonnegative[0] if len(nonnegative) else None
            if first is None:
                rate = np.nan
                assert row[method+'_rho_star_pct'] == '>20'
            else:
                j = first
                rate = 0. if not j else RATES[j-1]-y[j-1]*(RATES[j]-RATES[j-1])/(y[j]-y[j-1])
                assert abs(float(row[method+'_rho_star_pct'])-rate)<2e-5
            later = [] if first is None else [r for r,v in zip(RATES[first:],y[first:]) if v<0]
            # Suffixes of the five tested rates only. Last point alone qualifies.
            sustained = next((r for i,r in enumerate(RATES) if np.all(y[i:]>=0)),np.nan)
            strict = next((r for i,r in enumerate(RATES) if np.all(y[i:]>0)),np.nan)
            meta = {k:row[k] for k in ['protocol','track','split','morph','weighting']}
            rows.append(dict(**meta,method='3b-std' if method=='std' else method,
                **{f'd{r}':v for r,v in zip(RATES,y)},first_interpolated=rate,
                first_nonnegative=RATES[first] if first is not None else np.nan,
                negative_again=bool(later),negative_start=y[0]<0,
                first_later_negative=later[0] if later else np.nan,
                sustained_nonnegative=sustained,sustained_positive=strict,
                nonmonotone=bool((np.diff(y)>0).any() and (np.diff(y)<0).any())))
    data = pd.DataFrame(rows)
    assert len(data)==144 and len(data[data.weighting=='file'])==72
    save(data, 'crossings')
    q=data[data.weighting=='file']
    print(q.groupby(['method','negative_again','negative_start']).size())
    print('nonmonotone',q.nonmonotone.sum(),'attain',q.first_nonnegative.count(),
          'sustained',q.sustained_nonnegative.count())


def table3():
    # Digest-weighted comparator chosen once per track, then held fixed.
    manifest = json.loads(CLEAN_MANIFEST.read_text())['splits']
    ref = pd.read_csv(REV/'a_contrasts.csv').query(
        'weight=="hash" and metric=="AP" and ref=="best_trad"')
    rows = []
    for track,a in ref.groupby('track'):
        prefix,sp = track.split('-')
        base = RESULTS_DIR/'phase2_experiments/pre_stage3_closure'
        path, = base.glob(f'table2_complete_{prefix}_*_{sp}_Eva.csv')
        files = pd.read_csv(path)
        meta = pd.DataFrame(manifest[sp+'_Eva'])
        files = files.merge(meta[['file','sha256','source_group']],how='left',
                            on=['file','source_group'],validate='one_to_one')
        assert files.sha256.notna().all() and files.groupby('sha256').source_group.nunique().max()==1
        opponents = ['order_k10','order_k20','b1_w2_ev3nn','b1_w2_ev5th',
            'b1_selftrim_w2_10','b2_rank_median','norma_feat','softpatch_excl_lof']
        methods = list(a.method)
        cols = [k+'_AP' for k in opponents+methods]
        grouped = files.groupby(['source_group','sha256'])[cols].mean()*100
        best = grouped.iloc[:,:len(opponents)].mean().idxmax()
        assert len(methods)==3 and a.opponent.eq(best[:-3]).all()
        effects = grouped.iloc[:,len(opponents):].sub(grouped[best],axis=0)
        np.testing.assert_allclose(effects.mean(),a.delta,rtol=0,atol=1e-7)
        totals = effects.groupby(level=0).sum().to_numpy()
        n = len(totals)
        rng = np.random.default_rng(2027)
        tails = np.zeros((2,len(methods)),dtype=int)
        for block in range(100):
            ix = rng.integers(n,size=(10000,n))
            # Positive common denominator cancels in the two tail counts.
            s = totals[ix].sum(axis=1)
            tails += np.stack([(s<=0).sum(axis=0),(s>=0).sum(axis=0)])
            if block in [0,99]:
                B = (block+1)*10000
                for j,m in enumerate(methods):
                    rows.append(dict(track=track,method=m,opponent=best[:-3],sources=n,
                        digests=len(grouped),delta=effects.iloc[:,j].mean(),draws=B,
                        le_zero=tails[0,j],ge_zero=tails[1,j],
                        p=min(1.,2*(1+tails[:,j].min())/(B+1))))
    o = pd.DataFrame(rows)
    for b,g in o.groupby('draws'):
        assert len(g)==18
        p = g.p.sort_values()
        o.loc[p.index,'holm18'] = np.minimum(1.,np.maximum.accumulate(p.to_numpy()*np.arange(18,0,-1)))
    comp = o[o.draws==10000].merge(ref,on=['track','method','opponent'],validate='one_to_one')
    assert len(comp)==18
    np.testing.assert_allclose(comp.holm18_x,comp.holm18_y,rtol=0,atol=1e-7)
    save(o,'digest_tails')
    print(o.query('track=="R3-M" and method=="p3b_B8_m3_std25"').to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    point_ap()
    crossings()
    table3()

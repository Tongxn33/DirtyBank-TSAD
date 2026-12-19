#!/usr/bin/env python3
"""Rebuild R3-M scaler estimates from frozen per-file outputs.

Run: python src/revision_scaler.py
All score columns are percentages, all score differences are percentage points.
The Table 9 family consists of four prespecified contrasts for each combination
of cohort, weight and endpoint. Leave-one-source-out checks omit a source and
renormalize the remaining units. They are descriptive, not new hypothesis tests.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OLD = RES / "stage4_closure"
OUT = RES / "revision"
PAIRS = [('Robust', 'Prefix'), ('Robust', 'HB'), ('Oracle', 'HB'), ('Robust', 'Oracle')]
N_BOOT = 10000
SEED = 2027


def manifest():
    raw = json.loads((ROOT / "data/CLEAN_MANIFEST.json").read_text())
    m = pd.DataFrame(raw['splits']['M_Eva'])
    assert m.file.is_unique and m.sha256.str.fullmatch('[0-9a-f]{64}').all()
    assert m.groupby('sha256').source_group.nunique().max() == 1
    return m[['file', 'source_group', 'sha256', 'length', 'nominal_tr_index']]


def weighted(df):
    """One paired result per file (seed means), then one mean per content hash."""
    assert df.file.is_unique and not df.sha256.isna().any()
    yield 'file', df
    yield 'hash', df.groupby(['sha256', 'source_group'], as_index=False).mean(numeric_only=True)


def paired(frame, differences, tags, loo, family=False):
    """Paired percentile bootstrap, drawing G complete sources G times with replacement."""
    diffs = pd.DataFrame(differences, index=frame.index)
    if not np.isfinite(diffs.to_numpy()).all():
        raise ValueError(f"Missing contrast in {tags}")
    grouped = diffs.groupby(frame.source_group, sort=True)
    sums = grouped.sum()
    sizes = grouped.size().to_numpy()
    g = len(sizes)
    picks = np.random.default_rng(SEED).integers(0, g, size=(N_BOOT, g))
    means = sums.to_numpy()[picks].sum(1) / sizes[picks].sum(1)[:, None]
    ci = np.percentile(means, [2.5, 97.5], axis=0)
    p = np.minimum(1., 2 * (1 + np.minimum((means <= 0).sum(0), (means >= 0).sum(0))) / (N_BOOT + 1))
    if family:
        assert len(p) == 4
        rank = np.argsort(p)
        adjusted = np.empty_like(p)
        adjusted[rank] = np.minimum(1., np.maximum.accumulate(p[rank] * np.arange(4, 0, -1)))
    drops = (sums.sum().to_numpy() - sums.to_numpy()) / (len(frame) - sizes[:, None])
    for source, values, size in zip(sums.index, drops, sizes):
        loo.append({**tags, 'excluded': source, 'n_remaining': len(frame) - size,
                    **dict(zip(diffs.columns, values))})
    stats = []
    for j, k in enumerate(diffs):
        stats.append({**tags, 'contrast': k, 'n': len(frame), 'sources': g,
                      'mean': diffs[k].mean(), 'ci_lo': ci[0, j], 'ci_hi': ci[1, j],
                      'positive_sources': (sums[k] > 0).sum(), 'p': p[j],
                      **({'p_holm4': adjusted[j]} if family else {}),
                      'loso_min': drops[:, j].min(), 'loso_max': drops[:, j].max()})
    return stats


def write(name, data):
    pd.DataFrame(data).to_csv(OUT / f'scaler_{name}.csv', index=False, float_format='%.10g')


def t9(m):
    main = pd.read_csv(RES / 'task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv')
    route = pd.read_csv(OLD / 'exp_A4_ablations/a4_1_type_routed_scaler_M144.csv')
    raw = main.merge(route, on=['file', 'source_group', 'train_pos'], validate='1:1')
    raw = raw.merge(m, on=['file', 'source_group'], validate='1:1')
    assert len(raw) == len(main) == len(route) == 144
    assert raw.groupby('sha256').train_pos.nunique().max() == 1
    unrouted = raw[raw.n_routed_discrete == 0]
    assert len(unrouted) == 80
    np.testing.assert_allclose(unrouted.dirty_AP, unrouted.HighBreakdown_dirty_3nn_AP, rtol=0, atol=1e-8)
    frame = raw[['file','sha256','source_group','train_pos','rho_win']].copy()
    frame['normal_points'] = (raw.length - raw.nominal_tr_index) // 2 - raw.train_pos
    scales = {'Zscore':'StandardScaler', 'Robust':'RobustScaler_sklearn', 'MADstd':'MAD_std005', 'HB':'HighBreakdown'}
    for key, col in scales.items():
        frame[key+'_D'] = raw[col+'_dirty_3nn_AP']
        frame[key+'_O'] = raw[col+'_orcb_same_scaler_AP']
        frame[key+'_V'] = raw[col+'_dirty_3nn_VUS']
        frame[key+'_dsc'] = raw[col+'_orcb_clean_scaler_AP'] - frame[key+'_O']
        frame[key+'_dscV'] = raw[col+'_orcb_clean_scaler_VUS'] - raw[col+'_orcb_same_scaler_VUS']
        frame[key+'_blow'] = (raw[col+'_n_poisoned'] > 0).astype(int)
    for key, stem in [('Prefix','unsup_'), ('Oracle','')]:
        for suffix, rawname in [('D','dirty_AP'),('O','orcb_same_AP'),('V','dirty_VUS'),
                                ('dsc','delta_sc_AP'),('blow','blowup_gt10x')]:
            frame[key+'_'+suffix] = raw[stem+rawname]
    frame['Oracle_dscV'] = raw.delta_sc_VUS
    methods = list(scales) + ['Prefix','Oracle']
    fallback = frame.loc[frame.rho_win == 1]
    assert len(fallback) == 6 and fallback.source_group.eq('TAO').all() and fallback.normal_points.min() >= 10
    for key in methods:
        np.testing.assert_allclose(fallback[key+'_D'], fallback[key+'_O'], rtol=0, atol=1e-8)
    write('fallback', fallback)
    write('duplicates', frame.loc[frame.duplicated('sha256',keep=False),['file','source_group','sha256','rho_win']])
    means, stats, loo = [], [], []
    cohorts = {'All':frame, 'RD':frame[frame.train_pos>0], 'ZD':frame[frame.train_pos==0]}
    for name, cohort in cohorts.items():
        for w, f in weighted(cohort):
            tags = {'cohort':name,'weight':w}
            for k in methods:
                row = {**tags, 'method':k, 'n':len(f), 'sources':f.source_group.nunique(),
                       'dirty_AP':f[k+'_D'].mean(),'orcb_same_AP':f[k+'_O'].mean(),
                       'dirty_VUS':f[k+'_V'].mean(),'delta_sc_AP':f[k+'_dsc'].mean(),
                       'blowups':f[k+'_blow'].sum(), 'abs_delta_sc_gt5':(f[k+'_dsc'].abs()>5).sum()}
                # Prefix-routed clean-scaled VUS was not saved in the original run.
                if k+'_dscV' in f:
                    row['delta_sc_VUS'] = f[k+'_dscV'].mean()
                means.append(row)
            for code, metric in [('D','Dirty'),('O','OrCB')]:
                diffs = {a+'-'+b: f[a+'_'+code]-f[b+'_'+code] for a,b in PAIRS}
                stats.extend(paired(f, diffs, {**tags,'endpoint':metric}, loo, family=True))
    write('table9', means)
    write('table9_paired', stats)
    write('table9_loso', loo)
    print(pd.DataFrame(stats).query("endpoint=='Dirty'").round(4).to_string(index=False))


def decomposition(m):
    means, stats, loo = [], [], []
    for protocol, n in [('event_split',113),('cross_series',131)]:
        raw = pd.read_csv(OLD / f'stage45_patch/a1_exact_r3m_2x2_{protocol}.csv')
        assert raw.protocol.eq(protocol).all() and raw.file.nunique()==n
        assert raw.morph.nunique()==3 and len(raw)==9*n and set(raw.seed)=={2027,2028,2029}
        assert not raw.duplicated(['file','morph','seed']).any() and not raw.isna().any().any()
        files = raw.groupby(['file','morph'], as_index=False).mean(numeric_only=True)
        files = files.merge(m,on='file',validate='many_to_one')
        assert len(files)==3*n
        for morph, part in files.groupby('morph'):
            for w, f in weighted(part):
                tags = {'protocol':protocol,'morph':morph,'weight':w}
                cc, dc, cd, dd = [f[k+'_AP'] for k in ('CleanSc_CleanFull','DirtySc_CleanFull',
                                                         'CleanSc_DirtyBank','DirtySc_DirtyBank')]
                contrasts = {'refit':dc-cc, 'bank_clean_scaler':cd-cc, 'bank_dirty_scaler':dd-dc,
                             'interaction':(dd-dc)-(cd-cc), 'total':dd-cc}
                np.testing.assert_allclose(contrasts['refit']+contrasts['bank_clean_scaler']+
                                           contrasts['interaction'], contrasts['total'], atol=1e-10, rtol=0)
                means.append({**tags, 'n':len(f), 'sources': f.source_group.nunique(),
                              'CC':cc.mean(),'DC':dc.mean(),'CD':cd.mean(),'DD':dd.mean(),
                              **{k:x.mean() for k,x in contrasts.items()}})
                stats.extend(paired(f, contrasts,tags,loo))
    write('bank',means)
    write('bank_paired',stats)
    write('bank_loso',loo)
    print(pd.DataFrame(stats).query("contrast=='interaction'").round(4).to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    meta = manifest()
    t9(meta)
    decomposition(meta)

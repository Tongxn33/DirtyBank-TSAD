"""Read-only checks for the new V6 evidence and the corresponding LaTeX.

Run after the V6 aggregators. No original data, internet, GPU or TeX engine
is needed. The other two manuscript verifiers cover the main result tables.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
DEFAULT_TEX = ROOT / 'paper_vldb2027/VLDB-Template-main/main.tex'
KEY = ['split', 'file']


def load(name):
    return pd.read_csv(RESULTS / 'v6' / (name + '.csv'))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def mentions(tex, *tokens):
    """Require a local set of rounded numbers, not a verbatim sentence."""
    patterns = [r'(?<![\d.])' + re.escape(str(x)) + r'(?!\d|\.\d)' for x in tokens]
    if not any(all(re.search(p, block) for p in patterns)
               for block in re.split(r'\n\s*\n', tex)):
        raise ValueError(f'Missing numeric group in TeX: {tokens}')


def interval(row, lo='lo', hi='hi'):
    return f'[{row[lo]:.2f},{row[hi]:.2f}]'


def controls(tex):
    h = load('controls/history')
    key = KEY + ['morph', 'seed', 'protocol']
    require(len(h) == 213 * 3 * 3 * 2 and not h.duplicated(key).any(), 'history keys')
    cs = h[h.protocol == 'CS']
    multi = cs[cs.split == 'M']
    affected = multi[multi.header_mismatch > 0].file.nunique()
    require((cs.peer_suffix.sum(), cs.n_slots.sum(), cs[cs.peer_suffix > 0].file.nunique(),
             multi.header_mismatch.sum(), multi.n_slots.sum(), affected)
            == (5721, 13419, 210, 918, 5292, 25), 'suffix and header audit')
    mentions(tex, '5,721', '13,419', 210, 213)
    s = load('controls/sensitivity')
    good = s.query("subset=='same_headers' and metric=='AP_delta'")
    require(len(good) == 9 and good.n.eq(84-affected).all() and good.sources.eq(8).all()
            and good.avg.min() > 0, 'matching ordered headers')
    mentions(tex, 918, '5,292', affected, 59, f'{good.avg.min():.2f}', f'{good.avg.max():.2f}')

    clean = h.groupby(KEY + ['morph']).n_tiled.sum().eq(0)
    require(clean.groupby(level='morph').sum().to_dict() == {'M1': 8, 'M2': 38, 'M3': 80},
            'no reflection in either pool or any seed')
    free = s.query("subset=='no_reflection' and metric=='AP_delta' and morph!='M1'")
    require(len(free) == 12 and free.avg.min() > 0, 'no-reflection M2/M3 effects')
    mentions(tex, 38, 80)
    for pool, median, sole in [('ES', 2, 288), ('CS', 14, 0)]:
        rows = h[(h.protocol == pool) & (h.morph == 'M3')]
        require(len(rows) == 639 and rows.n_slots.eq(16).all() and
                rows.n_events.median() == median and rows.n_events.eq(1).sum() == sole,
                f'{pool} M3 distinct events')
    mentions(tex, 288, 639, 14)
    # Candidate availability is distinct from the number of observed events.
    slots = pd.read_csv(RESULTS / 'evidence/injection_slots.csv',
                        usecols=KEY + ['morph', 'donor_mode', 'candidates'])
    es = slots[slots.morph.str.startswith('M3') & slots.donor_mode.str.startswith('EventSplit')]
    count = es[KEY + ['candidates']].drop_duplicates().copy()
    count['split'] = count.split.str[0]
    svdb = h[h.source == 'SVDB'][KEY].drop_duplicates().merge(count, on=KEY, validate='1:1')
    single = s.query("subset=='single' and metric=='reduction'")
    require(len(count) == 213 and count.candidates.eq(1).sum() == 96 and
            len(svdb) == 37 and svdb.candidates.min() > 1 and len(single) == 6 and
            single.avg.lt(0).sum() == 5 and single.groupby('track').n.sum().eq(96).all(),
            'single eligible event subgroup')
    mentions(tex, 96, 37)
    r = s.query("subset=='all' and metric=='reduction'")
    sparse = r[r.morph == 'M3']
    local = r[r.morph != 'M3']
    reverse = {'R1-U', 'R1-M', 'R2-M'}
    for field in ('source_mean', 'no_SVDB'):
        inv = sparse[sparse[field] < 0]
        require(set(inv.track + '-' + inv.split) == reverse, field)
    require(len(local) == 12 and len(sparse) == 6 and r.avg.min() > 0 and
            local.low.min() > 0 and sparse.low.gt(0).sum() == 2 and
            local.loso_min.min() > 0, 'localized and dispersed reductions')
    mentions(tex, 12, f'{local.loso_min.min():.2f}')
    print('Controls OK: 213 targets, 3 seeds, 3 placements, 2 donor pools and 18 reductions.')


def batch(tex):
    c = load('batch/contrasts')
    core = c.query("cohort=='all' and weighting=='file' and selection=='file'")
    winners = {'AP': {('R2-U', '3a'), ('R2-M', '3a'), ('R3-M', '3b-std')},
               'VUS': {('R2-U', '3a')}}
    for metric, expected in winners.items():
        rows = core[core.metric == metric].sort_values('p')
        require(len(rows) == 18 and rows.batch.notna().sum() == 13 and
                not rows.duplicated(['track', 'method']).any(), metric + ' paired contrasts')
        # Missing pairs occupy planned slots but have no reported estimate or p value.
        for k in ['delta', 'p', 'holm18']:
            require(rows[k].isna().equals(rows.batch.isna()), 'missing pair: ' + k)
        holm = np.maximum.accumulate(rows.p.fillna(1).to_numpy() * np.arange(18, 0, -1))
        np.testing.assert_allclose(holm[:13].clip(max=1), rows.holm18.iloc[:13], atol=2e-9, rtol=0)
        win = rows[rows.holm18 < .05]
        require(set(zip(win.track, win.method)) == expected, metric + ' Holm decisions')
        if metric == 'AP':
            for _, row in win.iterrows():
                require(row.reselect_lo < 0 < row.reselect_hi, 'opponent reselection')
                mentions(tex, f'{row.delta:.2f}', interval(row, 'reselect_lo', 'reselect_hi'))
    mentions(tex, 13, 18)
    print('Table 3 OK: 13 paired and 5 unavailable per family, 3 AP and 1 VUS-PR pass Holm.')


def matching(tex):
    targets = load('reuse/targets')
    estimates = load('reuse/estimates').set_index(['split', 'measure'], verify_integrity=True)
    require(not targets.duplicated(KEY).any() and len(targets) == 51, 'matched targets')
    for sp, n, sources in [('U', 33, 15), ('M', 18, 10)]:
        t = targets[targets.split == sp]
        require(len(t) == n and t.source.nunique() == sources, 'matching cohort ' + sp)
        e = estimates.loc[sp]
        for arm in ['CS', 'matched']:
            gap = t[arm + '_ap'] - t.ES_ap
            reduction = gap - (t[arm + '_std'] - t.ES_std)
            np.testing.assert_allclose(t[arm + '_reduction'], reduction, atol=5e-11)
            np.testing.assert_allclose(gap.mean(), e.loc[arm + '_gap', 'mean'], atol=5e-11)
        change = e.loc['change_reduction']
        np.testing.assert_allclose((t.matched_reduction - t.CS_reduction).mean(), change['mean'],
                                   atol=5e-11)
        require(change.lo < 0 < change.hi and e.loc['matched_gap', 'lo'] > 0, 'interval signs')
        mentions(tex, f"{e.loc['CS_gap','mean']:.2f}", f"{e.loc['matched_gap','mean']:.2f}",
                 interval(e.loc['matched_gap']))
        mentions(tex, f"{change['mean']:+.2f}", interval(change))
    mentions(tex, 33, 18)
    print('M3 matching OK: paired differences and intervals on 33 U and 18 M targets.')


def extra(tex):
    p = load('extra/prefix_files')
    require(len(p) == p.file.nunique() == 114 and p.sha256.nunique() == 98, 'Prefix RD cohort')
    for metric in ['AP', 'VUS']:
        np.testing.assert_allclose(p['clean_' + metric] - p['same_' + metric], p['delta_' + metric],
                                   atol=2e-9, rtol=0)
    row = re.search(r'(?m)^\s*Prefix HB\s*&(.+)', tex)
    pair = f'{p.delta_AP.mean():+.2f}/{p.delta_VUS.mean():+.2f}'
    require(row is not None and pair in row[1].split('&')[3].replace(' ', ''), 'Table 9 ' + pair)
    event = load('extra/event3nn_panel3')
    f = event[event.weighting == 'file']
    changed = f[f.best7 != f.best8]
    require(len(f) == 6 and len(changed) == 1 and
            tuple(changed.iloc[0][['split', 'morph', 'best8']]) == ('U_Eva', 'M1', 'B1_3NN'),
            'file-weighted Panel 3 opponent change')
    u = changed.iloc[0]
    mentions(tex, f'{u.delta7:.2f}', f'{u.delta8:.2f}')
    mentions(tex, 'Event-3NN', f'{u.delta8:+.2f}', interval(u, 'ci_lo8', 'ci_hi8'))
    positive = event[event.reselect_lo8 > 0]
    require(len(positive) == 4 and positive.split.eq('U_Eva').all() and
            set(positive.morph) == {'M1', 'M2'}, 'Panel 3 reselection')
    swat = load('controls/swat_neighbors')
    for mode, correct in [('low', 172), ('high', 192)]:
        grid = swat[swat.threshold == mode]
        matches = sum(len({r.id0, r.id1, r.id2} & {r.ref0, r.ref1, r.ref2})
                      for r in grid.itertuples())
        require(grid.start.nunique() == len(grid) == 64 and matches == correct, 'SWaT ' + mode)
        mentions(tex, 64, f'{matches}/{len(grid)*3}')
    print(f'Panel 3, Table 9 ({pair}) and SWaT (172/192, 192/192) OK.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tex', default=DEFAULT_TEX, type=Path)
    tex = parser.parse_args().tex.read_text(encoding='utf-8')
    for audit in (controls, batch, matching, extra):
        audit(tex)


if __name__ == '__main__':
    main()

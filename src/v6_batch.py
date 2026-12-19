"""Table 3, V6: compare scores only within the export containing the comparator.

Use python src/v6_batch.py with the archived scores. Uses no model or raw data.
See results/v6/batch/README.md for the matching and selection rules.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from final_batch import (A, STD, IQR, D, O, TRAD, BASE, S1, ALIASES, P2, STREAM,
                         USE_S1, read)
from paths import CLEAN_MANIFEST, RESULTS_DIR

OUT = RESULTS_DIR / 'v6/batch'
FILTERS = {'3a': A, '3b-std': STD, '3b-IQR': IQR}
METRICS = ['AP', 'VUS']
B = 10_000
SEED = 2027


def read_scores(meta, name, sp, files, base):
    """Align all scores by exact file name and check the descriptive table."""
    rep = name[:2]
    base = base.loc[files].rename(columns={old+'_'+metric: new+'_'+metric
                            for new, old in ALIASES.items() for metric in METRICS})
    raw = {'base': base, 'stream1': read(STREAM / f'{sp}_{S1[rep]}.csv'),
           'table': read(P2 / f'pre_stage3_closure/table2_complete_{name}_{sp}.csv')}
    scores = {}
    for tag, f in raw.items():
        assert f.index.equals(files) and f.source_group.equals(meta.source_group)
        if 'train_pos' in f:
            np.testing.assert_array_equal(f.train_pos, meta.train_pos)
        assert f.columns.is_unique
        keys = [key for key in [D, *FILTERS.values(), *TRAD, O] if key+'_AP' in f]
        x = f[[k+'_'+metric for metric in METRICS for k in keys]] * 100.
        assert np.isfinite(x).all().all() and x.min().min() >= 0 and x.max().max() <= 100
        x.columns = pd.MultiIndex.from_product([METRICS, keys])
        scores[tag] = x
    for metric in METRICS:
        for k in [D, *FILTERS.values(), *TRAD, O]:
            tag = 'stream1' if k in USE_S1[rep] else 'base'
            np.testing.assert_allclose(scores[tag][metric, k], scores['table'][metric, k],
                                       atol=1e-10, rtol=0)
    # The legacy R1 base assembled several runs. Only pathA measures these
    # filters alongside Order-10. See task1_clean_r1_r2.build_task1_r1_paano.
    if rep == 'R1':
        scores['base'] = scores['base'].loc[:, pd.IndexSlice[:, [D, A, STD, 'order_k10', O]]]
    return scores


def holm(p):
    """Preserve all planned slots. Untestable pairs have no estimate or decision."""
    filled = p.fillna(1.).sort_values(kind='stable')
    adj = (filled * np.arange(len(p), 0, -1)).cummax().clip(upper=1.)
    return adj.reindex(p.index).where(p.notna())


def draws(frame, source):
    g = frame.groupby(source, sort=True)
    n = g.size().to_numpy()
    x = g.sum().to_numpy()
    idx = np.random.default_rng(SEED).integers(len(n), size=(B, len(n)))
    freq = np.zeros((B, len(n)), dtype=np.int64)
    np.add.at(freq, (np.arange(B)[:, None], idx), 1)
    return pd.DataFrame((freq @ x) / (freq @ n)[:, None], columns=frame.columns)


def summarize(delta, source, boot):
    totals = delta.groupby(source, sort=True).sum()
    counts = source.value_counts().reindex(totals.index)
    assert len(totals) > 1 and len(boot) == B
    loso = (delta.sum() - totals) / (len(delta) - counts)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(delta=delta.mean(), ci_low=lo, ci_high=hi,
                positive_sources=int((totals > 0).sum()), source_mean=(totals/counts).mean(),
                loso_min=loso.min(), loso_max=loso.max())


def same_export(x, lhs, rhs, prefer):
    """Preference depends on availability and provenance only."""
    for tag in [prefer, 'base' if prefer == 'stream1' else 'stream1']:
        if ('AP', rhs) in x[tag] and ('AP', lhs) in x[tag]:
            return tag
    return None


def sensitivity(meta, frames, cohort, weighting, selection):
    """Choose traditional opponent by AP in the assembled descriptive columns."""
    mask = {'all': meta.H >= 0, 'nonoverlap': meta.H >= 306, 'long': meta.H >= 1628}[cohort]
    part = meta.loc[mask]
    x = {k: f.loc[mask] for k, f in frames.items()}
    file_choice = x['table']['AP'][TRAD].mean().idxmax()
    src = part.source_group
    if weighting == 'digest':
        assert part.groupby('sha256').source_group.nunique().max() == 1
        src = part.groupby('sha256').source_group.first()
        x = {k: f.groupby(part.sha256).mean() for k, f in x.items()}
    best = file_choice if selection == 'file' else x['table']['AP'][TRAD].mean().idxmax()
    common = dict(cohort=cohort, weighting=weighting, selection=selection, opponent=best,
                  n=len(src), sources=src.nunique())
    return common, src, x


def analyze(track, meta, frames, key, tails):
    common, sources, x = sensitivity(meta, frames, *key)
    best = common['opponent']
    prefer = 'stream1' if best in USE_S1[track[:2]] else 'base'
    cache = {}
    for method, lhs in FILTERS.items():
        tag = same_export(x, lhs, best, prefer)
        for metric in METRICS:
            out = dict(**common, track=track, metric=metric, method=method, batch=tag)
            if tag is None:
                yield out
                continue
            if tag not in cache:
                cols = [t for t in TRAD if ('AP', t) in x[tag]]
                db = draws(x[tag], sources)
                idx = np.argmax(db['AP'][cols].to_numpy(), axis=1)
                cache[tag] = cols, db, idx
            cols, db, idx = cache[tag]
            delta = x[tag][metric, lhs] - x[tag][metric, best]
            boot = (db[metric, lhs] - db[metric, best]).to_numpy()
            p = min(1., 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (B + 1))
            out.update(**summarize(delta, sources, boot), p=p, candidates=len(cols),
                       candidates_in_export='|'.join(cols))
            # Re-select using only the traditional candidates in this export.
            # No re-selection diagnostic if the candidate set is a singleton.
            if len(cols) > 1:
                rival = db[metric][cols].to_numpy()[np.arange(B), idx]
                dynamic = db[metric, lhs].to_numpy() - rival
                lo, hi = np.percentile(dynamic, [2.5, 97.5])
                out.update(reselect_lo=lo, reselect_hi=hi,
                           reselect_fraction=(idx != cols.index(best)).mean())
            if metric == 'AP' and key == ('all', 'digest', 'digest'):
                tails[track, method] = delta.groupby(sources, sort=True).sum().to_numpy()
            yield out


def dirty_baseline(track, meta, x):
    """Use the filter's descriptive export if it also contains Dirty."""
    for subset, m in [('all', meta.train_pos >= 0), ('RD', meta.train_pos > 0),
                      ('ZD', meta.train_pos == 0)]:
        sources = meta.loc[m, 'source_group']
        cache = {}
        for method, lhs in FILTERS.items():
            prefer = 'stream1' if lhs in USE_S1[track[:2]] else 'base'
            tag = same_export(x, lhs, D, prefer)
            for metric in METRICS:
                out = dict(track=track, metric=metric, method=method, subset=subset,
                           batch=tag, n=int(m.sum()), sources=sources.nunique())
                if tag:
                    if tag not in cache:
                        cache[tag] = draws(x[tag].loc[m], sources)
                    delta = x[tag].loc[m, (metric, lhs)] - x[tag].loc[m, (metric, D)]
                    boot = cache[tag][metric, lhs] - cache[tag][metric, D]
                    out.update(summarize(delta, sources, boot))
                yield out


def repeat_digest(digest, tails):
    """Tail counts from nested 10k and 1M sets of source draws."""
    rows = []
    for track, f in digest.groupby('track'):
        methods = [m for m in FILTERS if (track, m) in tails]
        sums = np.column_stack([tails[track, m] for m in methods])
        n = len(sums)
        rng = np.random.default_rng(SEED)
        counts = np.zeros((2, len(methods)), dtype=int)
        for block in range(100):
            picks = rng.integers(n, size=(B, n))
            boot = sums[picks].sum(axis=1)
            counts[0] += (boot <= 0).sum(axis=0)
            counts[1] += (boot >= 0).sum(axis=0)
            if block in (0, 99):
                for row in f.itertuples():
                    record = dict(track=track, method=row.method, batch=row.batch, n=row.n,
                                  opponent=row.opponent, draws=(block + 1)*B)
                    if row.method in methods:
                        c = counts[:, methods.index(row.method)]
                        p = min(1., 2.*(1 + c.min())/(record['draws']+1))
                        record.update(p=p, nonpositive=c[0], nonnegative=c[1])
                        if block == 0:
                            np.testing.assert_allclose(p, row.p, rtol=0., atol=1e-10)
                    rows.append(record)
    result = pd.DataFrame(rows)
    assert result.groupby('draws').size().eq(18).all()
    result['holm18'] = result.groupby('draws').p.transform(holm)
    return result


def verify_against_archive(c, d):
    """Independent interval checks against final_batch.py's original per-export audit."""
    audit = pd.read_csv(RESULTS_DIR/'final/batch/contrasts.csv')
    by = ['track', 'metric', 'subset', 'lhs', 'rhs', 'batch']
    audit = audit.set_index(by, verify_integrity=True)
    primary = c.query('cohort=="all" and weighting=="file" and selection=="file"')
    for row in [*primary.itertuples(), *d.itertuples()]:
        if pd.isna(row.batch):
            assert pd.isna(row.delta)
            continue
        key = (row.track, row.metric, getattr(row, 'subset', 'all'), FILTERS[row.method],
               getattr(row, 'opponent', D), row.batch)
        a = audit.loc[key]
        np.testing.assert_allclose([row.delta, row.ci_low, row.ci_high], [a['mean'], a.lo, a.hi],
                                   rtol=0, atol=1e-8)
    assert primary.groupby('metric').delta.count().eq(13).all()


def main():
    manifest = json.loads(CLEAN_MANIFEST.read_text())['splits']
    rows, dirty, tails = [], [], {}
    for sp, n in [('U_Eva', 265), ('M_Eva', 138)]:
        bases = {k: read(RESULTS_DIR / path.format(sp)) for k, path in BASE.items()}
        files = pd.Index(sorted(set.intersection(*(set(f.index) for f in bases.values()))), name='file')
        meta = pd.DataFrame(manifest[sp]).set_index('file', verify_integrity=True).loc[files]
        meta = meta.assign(H=(meta.length-meta.nominal_tr_index)//2,
                           train_pos=bases['R3_RawRobust'].loc[files, 'train_pos'])
        assert len(meta) == n and meta.source_group.nunique() == (22 if n == 265 else 17)
        for name, base in bases.items():
            track = name[:2]+'-'+sp[0]
            frames = read_scores(meta, name, sp, files, base)
            for key in [('all','file','file'), ('nonoverlap','file','file'), ('long','file','file'),
                        ('all','digest','file'), ('all','digest','digest')]:
                rows.extend(analyze(track, meta, frames, key, tails))
            dirty.extend(dirty_baseline(track, meta, frames))
    c = pd.DataFrame(rows)
    group = ['cohort', 'weighting', 'selection', 'metric']
    for size, keys in [(18, group), (6, group+['method'])]:
        assert c.groupby(keys).size().eq(size).all()
        c[f'holm{size}'] = c.groupby(keys).p.transform(holm)
    d = pd.DataFrame(dirty)
    verify_against_archive(c, d)
    digest = c.query('cohort=="all" and weighting=="digest" and selection=="digest" and metric=="AP"')
    repeated = repeat_digest(digest, tails)
    OUT.mkdir(parents=True, exist_ok=True)
    for label, f in [('contrasts', c), ('dirty', d), ('digest_tails', repeated)]:
        f.to_csv(OUT/(label+'.csv'), index=False, float_format='%.10f')
    print(c.groupby(group).holm18.agg(tested='count', passed=lambda x: (x < .05).sum()))
    print(repeated.query('track=="R3-M" and method=="3b-std"').to_string(index=False))


if __name__ == '__main__':
    main()

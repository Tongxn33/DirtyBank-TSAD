#!/usr/bin/env python3
"""Effect of adding Event-3NN in the eight-method R1 DirtyEnc replay (Panel 3)."""
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / 'results'
OUT = RES / 'v6/extra'
TRAD7 = ['OK10','OK20','B1_5th','SelfTrim','RankMedian','WkM','SoftPatch_LOF']
TRAD8 = TRAD7 + ['B1_3NN']


def main():
    raw = pd.read_csv(RES/'revision/dirty_cells.csv')
    ref = pd.read_csv(RES/'revision/dirty_contrasts.csv').query(
        "panel=='full' and method=='3b_std'").set_index(['split','morph','weighting','ref'])
    assert len(raw)==2403 and set(raw.seed)=={2027,2028,2029}
    assert not raw.duplicated(['split','file','morph','seed']).any()
    assert set(raw.morph)=={'M1','M2','M3'}
    assert raw.groupby(['split','file','morph']).size().eq(3).all()
    rows = []
    for (split,placement), cells in raw.groupby(['split','morph']):
        cols = ['3b_std', *TRAD8]
        assert np.isfinite(cells[cols]).all().all()
        keys = ['source_group','sha256']
        files = cells.groupby(keys+['file'],as_index=False)[cols].mean()
        assert len(files)=={'U_Eva':154, 'M_Eva':113}[split]
        digests = files.groupby(keys,as_index=False)[cols].mean()
        assert len(digests)==files.sha256.nunique()
        for weighting, data in [('file',files),('sha256',digests)]:
            group = data.groupby('source_group',sort=True)[cols]
            n = group.ngroups
            sampled = np.random.default_rng(2027).integers(n,size=(10000,n))
            draw_means = (group.sum().to_numpy()[sampled].sum(1)
                          / group.size().to_numpy()[sampled].sum(1)[:,None])
            means = data[cols].mean()
            row = dict(split=split, morph=placement, weighting=weighting,
                       n_files=len(files), n_units=len(data), n_sources=n,
                       AP_std=means['3b_std'], AP_Event3NN=means['B1_3NN'])
            for methods, tag in [(TRAD7,'Table5_trad'),(TRAD8,'expanded_trad')]:
                k = len(methods)
                winner = means[methods].idxmax()
                fixed = means['3b_std']-means[winner]
                lo,hi = np.percentile(draw_means[:,0]-draw_means[:,cols.index(winner)], [2.5,97.5])
                rlo,rhi = np.percentile(draw_means[:,0]-draw_means[:,1:k+1].max(axis=1), [2.5,97.5])
                archived = ref.loc[(split,placement,weighting,tag)]
                assert archived.opponent==winner and archived.n_units==len(data)
                values = dict(delta=fixed,ci_lo=lo,ci_hi=hi,reselect_lo=rlo,reselect_hi=rhi)
                # Archived AP rows preserve ten significant figures.
                np.testing.assert_allclose(list(values.values()),
                    archived[list(values)].to_numpy(float),rtol=0,atol=2e-7)
                row.update({f'best{k}':winner, f'AP_best{k}':means[winner]})
                row.update({key+str(k):value for key,value in values.items()})
            row['change_in_margin'] = row['delta8']-row['delta7']
            rows.append(row)
    out = pd.DataFrame(rows)
    assert len(out)==12
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'event3nn_panel3.csv',index=False,float_format='%.10g')
    print(out[['split','morph','weighting','best7','best8','delta7','delta8']].to_string(index=False))


if __name__=='__main__':
    main()

"""Replay the R3 mixed-spike injections on CPU after the spikes experiment.

Set TSBAD_DATA_DIR and run python src/revision_spike_exposure.py. All rates
are percentages averaged over unique target files, with equal file weights.
An ordinary fault and a spike may touch the same window but never the same
point. A bank window is one of the sampled reference IDs, not every start.
"""
import hashlib

import numpy as np
import pandas as pd

from paths import resolve_csv_path
from revision_mechanisms import OUT, SEEDS, W, mixed, records, split, window_mask
from task2_b2_paano_complete import stable_file_hash
from task3_r3_protoA_and_scalers import fit_scaler


def replay(sp, rec):
    if hashlib.sha256(resolve_csv_path(rec).read_bytes()).hexdigest() != rec['sha256']:
        raise ValueError(f"SHA-256 mismatch for {rec['file']}")
    cached = pd.read_csv(OUT / 'mech_spikes' / f"{sp}_{rec['sha256']}.csv", dtype={'cell': str})
    assert cached.file.eq(rec['file']).all() and cached.seed.eq(SEEDS[0]).all()
    cached = cached.set_index(['morph', 'cell'], verify_integrity=True)
    x, _, _, donors = split(rec)
    loc, scale = fit_scaler(x, 'HighBreakdown')
    ids = np.linspace(0, len(x) - W, min(2048, len(x) - W + 1), dtype=np.int64)
    seed = SEEDS[0] * 100003 + stable_file_hash(rec['file'])
    for m, morph in enumerate(['M1', 'M2']):
        for cell, z, fault, spike in mixed(x, donors, seed, m):
            rate, amp = map(float, cell.split('_'))
            positions = np.flatnonzero(spike)
            assert len(positions) == (max(1, round(rate * len(x))) if rate else 0)
            assert not fault[positions].any() and np.all(np.diff(positions) > 1)
            if cell == '0.000_0':
                baseline, ordinary = z, fault.copy()
            np.testing.assert_array_equal(ordinary, fault)
            np.testing.assert_array_equal(z[spike == 0], baseline[spike == 0])
            scaled = (z[positions] - loc) / scale
            np.testing.assert_allclose(abs(scaled), amp, rtol=1e-10, atol=0)
            signs = np.sign(scaled)
            if cell == '0.001_100':
                low_ids, low_signs = positions, signs
            if cell == '0.001_1000':
                assert np.array_equal(positions, low_ids) and np.array_equal(signs, low_signs)
            if cell == '0.005_1000':
                assert spike[low_ids].all()
                np.testing.assert_array_equal(np.sign(z[low_ids] - loc), low_signs)

            fw, sw = window_mask(fault), window_mask(spike)
            a, b = fw[ids], sw[ids]
            prior = cached.loc[(morph, cell)]
            np.testing.assert_allclose(
                100 * np.array([fault.mean(), fw.mean(), a.mean()]),
                prior[['point_pct', 'win_pct', 'bank_pct']].to_numpy(float),
                rtol=0, atol=1e-6,
            )
            empty = not (a & ~b).any()
            for method in ('std', 'iqr'):
                assert pd.isna(prior[method + '_no_spike_retained']) == empty
            yield dict(
                split=sp[0], morph=morph, cell=cell, source=rec['source_group'],
                spike_pt_pct=100 * spike.mean(), spike_win_pct=100 * sw.mean(),
                ordinary_bank_pct=100 * a.mean(), spike_bank_pct=100 * b.mean(),
                mixed_bank_pct=100 * (a & b).mean(), union_bank_pct=100 * (a | b).mean(),
                mixed_among_ordinary_pct=100 * b[a].mean(), empty_no_spike=empty,
            )


def main():
    rows = []
    for sp, expected in [('U_Eva', 140), ('M_Eva', 98)]:
        targets = list(records(sp, 'spikes'))
        assert len(targets) == expected
        for rec in targets:
            rows.extend(replay(sp, rec))
        print(f'Checked {len(targets)} {sp} files', flush=True)
    frame = pd.DataFrame(rows)
    groups = frame.groupby(['split', 'morph', 'cell'])
    result = groups[[k for k in frame if k.endswith('_pct')]].mean()
    result['n'] = groups.size()
    result['sources'] = groups.source.nunique()
    result['spike_pt_min_pct'] = groups.spike_pt_pct.min()
    result['spike_pt_max_pct'] = groups.spike_pt_pct.max()
    result['empty_no_spike_n'] = groups.empty_no_spike.sum()
    assert len(result) == 16 and len(frame) == 238 * 8
    result.to_csv(OUT / 'spike_exposure.csv', float_format='%.8f')
    print(result.round(4).to_string())


if __name__ == '__main__':
    main()

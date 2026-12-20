#!/usr/bin/env python3
"""
Clean-room evaluation utilities importing ONLY the official upstream TSB-AD repository
(TSB_AD.evaluation.basic_metrics.generate_curve) and standard scikit-learn / NumPy / SciPy.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from scipy.signal import argrelextrema
from sklearn.metrics import average_precision_score, roc_auc_score

from paths import get_tsbad_upstream_dir  # noqa: E402
from tsbad_vus_fast import volume_rank_cache_tsbad  # noqa: E402

_OFFICIAL_METRICOR = None
_GENERATE_CURVE = None


def _ensure_tsbad_loaded() -> None:
    global _OFFICIAL_METRICOR, _GENERATE_CURVE
    if _OFFICIAL_METRICOR is not None:
        return
    tsbad_dir = get_tsbad_upstream_dir()
    if str(tsbad_dir) not in sys.path:
        sys.path.insert(0, str(tsbad_dir))
    from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve

    _OFFICIAL_METRICOR = basic_metricor()
    _GENERATE_CURVE = generate_curve


def find_length_rank_official(data: np.ndarray, rank: int = 1) -> int:
    """Pure NumPy/SciPy FFT ACF period estimator matching TSB-AD find_length_rank(data, rank=1)."""
    x = np.asarray(data, dtype=np.float64).squeeze()
    if x.ndim > 1:
        return 100
    if rank == 0:
        return 1
    x = x[: min(20000, len(x))]
    n = len(x)
    if n < 10:
        return 125
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc))
    if var <= 1e-12:
        return 125
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(xc, n=nfft)
    ac = np.fft.irfft(fx * np.conj(fx), n=nfft)[: min(n, 401)] / var
    base = 3
    if len(ac) <= base + 3:
        return 125
    auto_corr = ac[base:]
    local_max = argrelextrema(auto_corr, np.greater)[0]
    if len(local_max) == 0:
        return 125
    best = int(local_max[int(np.argmax(auto_corr[local_max]))])
    if best < 3 or best > 300:
        return 125
    return best + base


def evaluate_score_official_tsbad(
    y_true: np.ndarray,
    score: np.ndarray,
    sliding_window: int,
    thre: int = 250,
) -> dict[str, float]:
    """Compute AP, AUC-ROC, and official upstream TSB-AD VUS-PR / VUS-ROC."""
    y_int = np.asarray(y_true, dtype=np.int64)
    sc64 = np.nan_to_num(np.asarray(score, dtype=np.float64), nan=0.0, posinf=1e12, neginf=0.0)
    ap = float(average_precision_score(y_int, sc64))
    auroc = float(roc_auc_score(y_int, sc64))
    _ensure_tsbad_loaded()
    p_eff = max(1, int(sliding_window))
    if thre == 250:
        _, _, _, _, vus_roc, vus_pr = volume_rank_cache_tsbad(
            _OFFICIAL_METRICOR, y_int, sc64, p_eff, thre=250
        )
    else:
        _, _, _, _, _, _, vus_roc, vus_pr = _GENERATE_CURVE(
            y_int, sc64, p_eff, version="opt", thre=thre
        )
    return {
        "AP": ap,
        "VUS_PR": float(vus_pr),
        "VUS_ROC": float(vus_roc),
        "AUC_ROC": auroc,
    }


def evaluate_scores_dict_official_tsbad(
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    sliding_window: int,
    thre: int = 250,
) -> dict[str, dict[str, float]]:
    return {
        k: evaluate_score_official_tsbad(y_true, sc, sliding_window, thre=thre)
        for k, sc in scores.items()
    }


def distribute_patch_scores_to_points(
    patch_scores: np.ndarray,
    patch_size: int,
    num_points: int,
) -> np.ndarray:
    """Exact overlap-averaged stride-1 window-to-point score distribution."""
    ps = np.nan_to_num(np.asarray(patch_scores, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(ps)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(ps, out=csum[1:])
    idx = np.arange(num_points, dtype=np.int64)
    lo = np.maximum(0, idx - patch_size + 1)
    hi = np.minimum(n - 1, idx)
    sums = csum[hi + 1] - csum[lo]
    counts = (hi - lo + 1).astype(np.float64)
    out = np.divide(sums, counts, out=np.zeros(num_points, dtype=np.float64), where=counts > 0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def distribute_strided_scores_to_points(
    scores: np.ndarray,
    starts: np.ndarray,
    patch_size: int,
    num_points: int,
) -> np.ndarray:
    """Exact overlap-averaged strided window-to-point score distribution."""
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    st = np.asarray(starts, dtype=np.int64)
    diff_s = np.zeros(num_points + 1, dtype=np.float64)
    diff_c = np.zeros(num_points + 1, dtype=np.float64)
    ends = np.minimum(st + patch_size, num_points)
    np.add.at(diff_s, st, sc)
    np.add.at(diff_s, ends, -sc)
    np.add.at(diff_c, st, 1.0)
    np.add.at(diff_c, ends, -1.0)
    sums = np.cumsum(diff_s[:-1])
    cnts = np.cumsum(diff_c[:-1])
    out = np.divide(sums, cnts, out=np.zeros(num_points, dtype=np.float64), where=cnts > 0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def cluster_bootstrap_ci(
    df,
    col_a: str,
    col_b: str,
    n_boot: int = 5000,
    seed: int = 2027,
    scale: float = 100.0,
) -> tuple[float, float, float, int, int]:
    """5,000-resample source-group cluster bootstrap 95% CI for mean(col_a - col_b)."""
    rng = np.random.default_rng(seed)
    diffs = (df[col_a].to_numpy(dtype=np.float64) - df[col_b].to_numpy(dtype=np.float64)) * scale
    groups = df["source_group"].to_numpy()
    uniq = np.unique(groups)
    g_idx = [np.flatnonzero(groups == g) for g in uniq]
    obs = float(np.mean(diffs))
    pos_g = int(sum(1 for ix in g_idx if float(np.mean(diffs[ix])) > 0.0))
    G = len(uniq)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, G, size=G)
        vals = np.concatenate([diffs[g_idx[p]] for p in pick])
        boots[b] = float(np.mean(vals))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi), pos_g, G

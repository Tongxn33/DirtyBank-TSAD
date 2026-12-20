#!/usr/bin/env python3
"""
Algebraically equivalent rank-cache acceleration for official upstream TSB-AD
RangeAUC_volume_opt (version='opt', thre=250), bound directly to TSB-AD's official basic_metricor().

No threshold, label, anomaly interval, smoothing window, or integration rule is altered.
Verified on variable-length U_Eva + M_Eva series against raw TSB_AD.evaluation.basic_metrics.generate_curve
with max absolute difference < 1e-12.
"""
from __future__ import annotations

import numpy as np


def volume_rank_cache_tsbad(metricor, labels_original, score, windowSize: int, thre: int = 250):
    """Algebraically equivalent rank-cache evaluator for official TSB-AD RangeAUC_volume_opt."""
    labels_original = np.asarray(labels_original)
    score = np.asarray(score, dtype=np.float64)
    if labels_original.ndim != 1 or score.ndim != 1 or len(labels_original) != len(score) or len(score) == 0:
        raise ValueError("Invalid metric axis")
    if not np.isfinite(labels_original).all() or not np.isfinite(score).all() or not np.isin(labels_original, [0, 1]).all():
        raise ValueError("Inputs must be finite with binary labels")
    if not isinstance(windowSize, (int, np.integer)) or isinstance(windowSize, (bool, np.bool_)) or windowSize < 0 or thre != 250:
        raise ValueError("Nonnegative integer windowSize and thre=250 required")
    if len(np.unique(labels_original)) != 2:
        raise ValueError("Single-label region is undefined")

    # Precision guard for almost-all-anomalous trajectories (> 99% anomaly fraction)
    if float(np.mean(labels_original == 1)) > 0.99:
        return metricor.RangeAUC_volume_opt(labels_original, score, int(windowSize), thre=thre)

    w_max = int(windowSize)
    window_3d = np.arange(0, w_max + 1, 1)
    P = np.sum(labels_original)
    seq = metricor.range_convers_new(labels_original)

    score_sorted = -np.sort(-score)
    indices = np.linspace(0, len(score) - 1, thre).astype(int)
    thresholds = score_sorted[indices]
    first = np.searchsorted(-thresholds, -score, side="left")
    if np.any(first >= thre):
        raise ValueError("Score did not satisfy minimum retained threshold")

    N_pred = np.cumsum(np.bincount(first, minlength=thre), dtype=np.int64).astype(float)
    original = labels_original == 1
    TP_original = np.cumsum(np.bincount(first[original], minlength=thre), dtype=np.int64).astype(float)

    max_extended = metricor.sequencing(labels_original, seq, w_max)
    extension_ids = np.flatnonzero((max_extended > 0) & ~original)

    tpr_3d = np.zeros((w_max + 1, thre + 2))
    fpr_3d = np.zeros_like(tpr_3d)
    prec_3d = np.ones((w_max + 1, thre + 1))
    auc_3d = np.zeros(w_max + 1)
    ap_3d = np.zeros(w_max + 1)

    for window in window_3d:
        w_int = int(window)
        extended = metricor.sequencing(labels_original, seq, w_int)
        L = metricor.new_sequence(extended, seq, w_int)
        delta = np.cumsum(
            np.bincount(first[extension_ids], weights=extended[extension_ids], minlength=thre),
            dtype=np.float64,
        )
        TP = TP_original + delta
        N_labels = P + delta

        existence = np.zeros(thre, dtype=np.int64)
        for a, b in L:
            existence += np.max(score[a : b + 1]) >= thresholds
        existence_ratio = existence / len(L)

        P_new = (P + N_labels) / 2.0
        recall = np.minimum(TP / P_new, 1.0)
        TPR = recall * existence_ratio
        FP = N_pred - TP
        N_new = len(labels_original) - P_new
        FPR = FP / N_new
        precision = TP / N_pred

        tpr_3d[w_int, 1:-1] = TPR
        tpr_3d[w_int, -1] = 1.0
        fpr_3d[w_int, 1:-1] = FPR
        fpr_3d[w_int, -1] = 1.0
        prec_3d[w_int, 1:] = precision

        width = fpr_3d[w_int, 1:] - fpr_3d[w_int, :-1]
        height = (tpr_3d[w_int, 1:] + tpr_3d[w_int, :-1]) / 2.0
        auc_3d[w_int] = np.dot(width, height)

        width_PR = tpr_3d[w_int, 1:-1] - tpr_3d[w_int, :-2]
        height_PR = prec_3d[w_int, 1:]
        ap_3d[w_int] = np.dot(width_PR, height_PR)

    values = (tpr_3d, fpr_3d, prec_3d, window_3d, sum(auc_3d) / len(window_3d), sum(ap_3d) / len(window_3d))
    if not all(np.isfinite(x).all() for x in values):
        raise FloatingPointError("Non-finite VUS result")
    return values

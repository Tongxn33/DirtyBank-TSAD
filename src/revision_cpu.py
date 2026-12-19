"""Isolate Table 7 CPU build costs using a prepared MITDB bank.

Run with --input <npz> on Linux for a pinned single-thread measurement.
Omit --input to verify the raw CSV and reconstruct the summary on any host.

Weighted k-means includes fitting, center selection and recurrence weights.
LOF includes the host float32-to-float64 conversion, LOF and quantile mask.
The timing excludes GPU distance computation, host transfer and all inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
from pathlib import Path

from paths import RESULTS_DIR

OUT = RESULTS_DIR / "revision"
RAW = OUT / "cpu_rounds.csv"
SUMMARY = OUT / "cpu_summary.csv"
METHODS = ("weighted_kmeans", "lof_mm", "lof_direct")
WARMUP, ROUNDS = 5, 20
R, D = 2048, 64


def schedule():
    import numpy as np

    rng = np.random.default_rng(2027)
    for phase, count in (("warmup", WARMUP), ("timed", ROUNDS)):
        for rnd in range(1, count + 1):
            for pos, name in enumerate(rng.permutation(METHODS), 1):
                yield phase, rnd, pos, str(name)


def digest(*arrays):
    sha = hashlib.sha256()
    for a in arrays:
        sha.update(a.tobytes())
    return sha.hexdigest()


def benchmark(path, cpu):
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if cpu is None else cpu
    if cpu not in allowed:
        raise ValueError(f"CPU {cpu} outside process affinity {allowed}")
    os.sched_setaffinity(0, {cpu})
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    import numpy as np
    import sklearn
    from threadpoolctl import threadpool_info, threadpool_limits
    from macro_defenses import WINDOW, compute_lof_from_dist_matrix

    with np.load(path, allow_pickle=False) as f:
        zr, ref_ids, length = f["zr_t7"], f["t7_ref_ids"], f["t7_L_tr"]
        mm, direct = f["rr_mm"], f["rr_direct"]
    L_tr = int(length.item())
    assert L_tr == 50000 and zr.shape == (R, D)
    assert np.array_equal(ref_ids, np.linspace(0, L_tr - WINDOW, R, dtype=np.int64))
    assert mm.shape == direct.shape == (R, R)
    for arr in (zr, mm, direct):
        assert arr.dtype == np.float32 and np.isfinite(arr).all()
    assert (mm >= 0).all() and (direct >= 0).all()
    # Verify the bank against a sample of direct distances before timing.
    selected = np.arange(0, R, 127)
    distances = np.linalg.norm(zr[selected, None] - zr[None, selected], axis=2)
    np.testing.assert_allclose(direct[np.ix_(selected, selected)], distances, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(mm[np.ix_(selected, selected)], distances, atol=2e-3, rtol=1e-3)
    bank_hash = digest(zr, ref_ids, length, mm, direct)
    excl_w = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW

    # Verbatim local function from stage4_exp_A2_systems_faiss.benchmark_table7_steady_clock.
    def fit_weighted_kmeans_bank(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.cluster import MiniBatchKMeans
        K = min(20, max(2, len(x_np) // 16))
        km = MiniBatchKMeans(n_clusters=K, random_state=2027, batch_size=1024, n_init=3, max_iter=100)
        labels = km.fit_predict(x_np.astype(np.float32))
        centers = km.cluster_centers_.astype(np.float64)
        uniq = np.unique(labels)
        centers = centers[uniq]
        K_eff = len(uniq)
        if K_eff == 1:
            return centers.astype(np.float32), np.ones(1, dtype=np.float32)
        c_norm = np.sum(centers * centers, axis=1)
        c_d = np.sqrt(np.maximum(c_norm[:, None] + c_norm[None, :] - 2.0 * (centers @ centers.T), 0.0))
        np.fill_diagonal(c_d, 0.0)
        avg_inter = np.maximum(np.sum(c_d, axis=1) / max(1, K_eff - 1), 1e-6)
        avg_inter = np.maximum(avg_inter, np.median(avg_inter) * 0.1 + 1e-6)
        n_blocks = 16
        block_ids = np.clip((ref_ids * n_blocks) // max(1, L_tr), 0, n_blocks - 1)
        weights = np.zeros(K_eff, dtype=np.float64)
        for idx_k, orig_k in enumerate(uniq):
            m = labels == orig_k
            freq = float(np.mean(m))
            b_cov = float(len(np.unique(block_ids[m]))) / n_blocks
            span = float(np.max(ref_ids[m]) - np.min(ref_ids[m])) / max(1.0, float(L_tr))
            weights[idx_k] = (freq * freq * (0.5 * (b_cov + span) + 1e-3)) / avg_inter[idx_k]
        w_sum = float(np.sum(weights))
        weights = weights / w_sum if w_sum > 1e-12 else np.ones(K_eff) / K_eff
        return centers.astype(np.float32), weights.astype(np.float32)

    def build_lof(matrix):
        rr = matrix.astype(np.float64)
        lv = compute_lof_from_dist_matrix(rr, k=20, excl_mask=excl_w)
        return lv <= float(np.quantile(lv, 0.90))

    jobs = {"weighted_kmeans": lambda: fit_weighted_kmeans_bank(zr),
            "lof_mm": lambda: build_lof(mm), "lof_direct": lambda: build_lof(direct)}
    rows = []
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert pools and all(pool["num_threads"] == 1 for pool in pools)
        for phase, rnd, pos, method in schedule():
            assert os.sched_getaffinity(0) == {cpu}
            run = jobs[method]
            cpu_start = time.process_time_ns()
            start = time.perf_counter_ns()
            result = run()
            elapsed_ns = time.perf_counter_ns() - start
            cpu_ns = time.process_time_ns() - cpu_start
            if method == "weighted_kmeans":
                centers, weights = result
                assert np.isfinite(centers).all() and np.isclose(weights.sum(), 1)
                retained, signature = len(centers), digest(centers, weights)
            else:
                retained, signature = int(result.sum()), digest(result)
            rows.append(dict(phase=phase, round=rnd, position=pos, method=method,
                             wall_ns=elapsed_ns, cpu_ns=cpu_ns, cpu=cpu, threads=1,
                             R_eff=retained, input_sha256=bank_hash, result_sha256=signature,
                             numpy=np.__version__, sklearn=sklearn.__version__))
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
    return rows


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize():
    import numpy as np

    with RAW.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["phase"], int(r["round"]), int(r["position"]), r["method"])
            for r in rows] == list(schedule()), "Incomplete or reordered measurement log"
    assert {r["threads"] for r in rows} == {"1"}
    for col in ("cpu", "input_sha256", "numpy", "sklearn"):
        assert len({r[col] for r in rows}) == 1
    summaries = []
    for name in METHODS:
        part = [r for r in rows if r["method"] == name]
        assert len({(r["result_sha256"], r["R_eff"]) for r in part}) == 1
        n = int(part[0]["R_eff"])
        assert (1 <= n <= 20) if name == "weighted_kmeans" else (int(.9 * R) <= n <= R)
        assert all(int(r["wall_ns"]) > 0 and int(r["cpu_ns"]) > 0 for r in part)
        timed = [r for r in part if r["phase"] == "timed"]
        wall = np.array([int(r["wall_ns"]) for r in timed]) / 1e6
        cpu = np.array([int(r["cpu_ns"]) for r in timed]) / 1e6
        q1, med, q3 = np.percentile(wall, [25, 50, 75])
        summaries.append(dict(method=name, cpu=part[0]["cpu"], threads=1,
                              warmups=WARMUP, rounds=len(timed), R_eff=n,
                              build_med_ms=round(float(med), 6), build_iqr_ms=round(float(q3-q1), 6),
                              min_ms=round(float(wall.min()), 6), max_ms=round(float(wall.max()), 6),
                              process_med_ms=round(float(np.median(cpu)), 6)))
        print(f"{name}  median {med:.4f} ms  IQR {q3-q1:.4f} ms  n={len(timed)}")
    write_rows(SUMMARY, summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Prepared Table 7 NPZ for fresh measurements")
    parser.add_argument("--cpu", type=int, help="Logical CPU number (default: first allowed)")
    args = parser.parse_args()
    if args.input is not None:
        results = benchmark(args.input, args.cpu)
        OUT.mkdir(parents=True, exist_ok=True)
        write_rows(RAW, results)
    summarize()

"""Split Table 7 LOF build into distance, transfer and CPU wall times.

Use --run --cpu N with CUDA_VISIBLE_DEVICES set to one GPU for fresh data.
Omit --run to check the recorded trial order, component sums and masks and
rebuild the summary on a CPU. All four paths receive the same fixed bank.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

from paths import RESULTS_DIR

OUT = RESULTS_DIR / "revision"
RAW, SUMMARY = OUT / "lof_rounds.csv", OUT / "lof_summary.csv"
MODES = {"gemm_default": "use_mm_for_euclid_dist_if_necessary",
         "exact_nomm": "donot_use_mm_for_euclid_dist"}
CASES = [(m, t) for m in MODES for t in ("cpu", "pinned")]
STAGES = ("distance", "d2h", "cpu_lof", "total")
WARMUP, ROUNDS = 5, 20
R, D = 2048, 64


def schedule():
    import numpy as np

    rng = np.random.default_rng(2027)
    for phase, n in (("warmup", WARMUP), ("timed", ROUNDS)):
        for i in range(1, n + 1):
            for pos, case in enumerate(rng.permutation(len(CASES)), 1):
                yield phase, i, pos, *CASES[case]


def run(cpu):
    if cpu is None:
        cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

    import resource
    import numpy as np
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits
    import stage4_exp_A2_systems_faiss as suite
    from macro_defenses import WINDOW, compute_lof_from_dist_matrix

    torch.set_num_threads(1)
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(.35, 6 * 2**30 / torch.cuda.get_device_properties(dev).total_memory), dev)
    with threadpool_limits(limits=1):
        data = suite.get_real_embeddings_mitdb_swat(dev, "", only_table7=True)
        zr, ids = data["zr_t7"], data["t7_ref_ids"]
        assert zr.shape == (R, D) and zr.dtype == np.float32
        excl = np.abs(ids[:, None] - ids[None, :]) < WINDOW
        bank = torch.tensor(zr, dtype=torch.float32, device=dev)
        buf = torch.empty((R, R), dtype=torch.float32, device="cpu", pin_memory=True)
        assert buf.is_pinned() and buf.numel() * buf.element_size() == 16 * 2**20
        meta = dict(cpu=cpu, threads=1, source=data["t7_source"], bank_dirty_pct=data["t7_bank_dirty_pct"],
                    bank_sha256=hashlib.sha256(zr.tobytes()).hexdigest(), transfer_bytes=buf.numel() * buf.element_size(),
                    gpu=torch.cuda.get_device_name(dev), torch=str(torch.__version__), cuda=torch.version.cuda)
        suite.sustained_gpu_warmup(dev, seconds=3.)
        assert all(p["num_threads"] == 1 for p in threadpool_info())
        rows = []
        clock = time.perf_counter_ns
        with torch.inference_mode():
            for phase, rnd, pos, mode, transfer in schedule():
                assert os.sched_getaffinity(0) == {cpu}
                torch.cuda.synchronize(dev)
                usage0 = resource.getrusage(resource.RUSAGE_SELF)
                start_cpu = time.process_time_ns()
                start = clock()
                rr = torch.cdist(bank, bank, compute_mode=MODES[mode])
                torch.cuda.synchronize(dev)
                after_dist = clock()
                # Compare the original allocation on each call to reuse of a
                # single preallocated 16 MiB pinned buffer. Both are blocking.
                host = rr.cpu() if transfer == "cpu" else buf.copy_(rr, non_blocking=False)
                torch.cuda.synchronize(dev)
                after_d2h = clock()
                matrix = host.numpy().astype(np.float64)
                del host, rr
                lof = compute_lof_from_dist_matrix(matrix, k=20, excl_mask=excl)
                mask = lof <= float(np.quantile(lof, .90))
                del matrix, lof
                end = clock()
                proc = time.process_time_ns() - start_cpu
                usage = resource.getrusage(resource.RUSAGE_SELF)
                rows.append(dict(phase=phase, round=rnd, position=pos, mode=mode, transfer=transfer,
                                 distance_ns=after_dist-start, d2h_ns=after_d2h-after_dist,
                                 cpu_lof_ns=end-after_d2h, total_ns=end-start, process_ns=proc,
                                 minor_faults=usage.ru_minflt-usage0.ru_minflt,
                                 major_faults=usage.ru_majflt-usage0.ru_majflt,
                                 voluntary_switches=usage.ru_nvcsw-usage0.ru_nvcsw,
                                 involuntary_switches=usage.ru_nivcsw-usage0.ru_nivcsw,
                                 R_eff=int(mask.sum()), mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                                 **meta))
                if pos == len(CASES) and rnd % 5 == 0:
                    print(phase, rnd, "completed", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW, index=False)


def check():
    import numpy as np
    import pandas as pd

    df = pd.read_csv(RAW)
    keys = ["phase", "round", "position", "mode", "transfer"]
    assert list(df[keys].itertuples(index=False, name=None)) == list(schedule())
    assert set(df.threads) == {1} and set(df.transfer_bytes) == {16 * 2**20}
    assert df[["cpu", "source", "bank_sha256", "gpu", "torch", "cuda"]].nunique().eq(1).all()
    assert (df[[s + "_ns" for s in STAGES]] > 0).all().all()
    assert (df.distance_ns + df.d2h_ns + df.cpu_lof_ns == df.total_ns).all()
    assert df.R_eff.between(int(.90 * R), R).all()
    # Per distance mode the transfer path cannot change the mask. Record
    # cross-mode agreement separately, as cdist kernels can differ at ties.
    for _, part in df.groupby("mode"):
        assert part.mask_sha256.nunique() == 1 and part.R_eff.nunique() == 1
    summary = []
    for (mode, transfer), group in df[df.phase == "timed"].groupby(["mode", "transfer"], sort=False):
        assert len(group) == ROUNDS
        row = dict(mode=mode, transfer=transfer, n=len(group), R_eff=int(group.R_eff.iloc[0]),
                   identical_masks_all_modes=df.mask_sha256.nunique() == 1)
        for stage in STAGES:
            ms = group[stage + "_ns"].to_numpy() / 1e6
            q1, med, q3 = np.percentile(ms, [25, 50, 75])
            row[stage + "_med_ms"] = med
            row[stage + "_iqr_ms"] = q3 - q1
            row[stage + "_max_ms"] = ms.max()
        summary.append(row)
    stats = pd.DataFrame(summary).sort_values(["mode", "transfer"])
    stats.to_csv(SUMMARY, index=False, float_format="%.6f")
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.run:
        run(args.cpu)
    check()

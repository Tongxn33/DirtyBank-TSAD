"""AP-only paired Chronos-2 query-stride audit. Run --mode raw on one CUDA GPU.

A-U uses all 265 Table 3 targets. ES uses the shortest evaluation-file input
(total T, filename tie-break) per source per split, requiring
(T - tr + 2 min(tr,2048)) C <= 500,000 before encoding. This is a deliberate
short-file diagnostic, not an estimate over all ES. Each clean or dirty bank
and each dense query embedding is shared between both stride settings.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from paths import CLEAN_MANIFEST, RESULTS_DIR, get_chronos2_dir, resolve_csv_path

OUT = RESULTS_DIR / "revision"
ES = RESULTS_DIR / "phase2_experiments/stream2_r2_protoB/runs/event_split"
AU = RESULTS_DIR / "stage4_closure/stage7_closure/a1_r2u_n265_stride1_full.csv"
BASE = ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25")
EXTRA = ("b1_w2_ev3nn", "b1_selftrim_w2_10", "b1_w2_ev5th")
LIMIT = 500_000


def select():
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    a = set(pd.read_csv(AU).file)
    selected = []
    for split in ("U_Eva","M_Eva"):
        b = {p.stem+".csv" for p in (ES / split).glob("*.json")}
        assert len(b) == (154 if split == "U_Eva" else 113)
        seen = set()
        for rec in sorted(manifest[split], key=lambda r: (r["length"],r["file"])):
            fn, src = rec["file"], rec["source_group"]
            if fn not in b or src in seen:
                continue
            seen.add(src)
            tr = int(rec["nominal_tr_index"])
            cost = (rec["length"] - tr + 2 * min(tr, 2048)) * rec["channels"]
            if cost <= LIMIT:
                selected.append(("ES", split, rec))
    selected.extend(("A","U_Eva",rec) for rec in sorted(manifest["U_Eva"], key=lambda r: (r["length"],r["file"]))
                    if rec["file"] in a)
    assert len(a) == 265
    return selected


def scores(zr, ze, ids, device, protocol):
    import torch
    from macro_defenses import WINDOW, compute_macro_3b_keep_mask, gpu_event_knn_chunk, make_block_slices

    bank = torch.as_tensor(zr, dtype=torch.float32, device=device)
    pieces = make_block_slices(len(ids), 10)
    # Follow the respective original score kernels: stage7 R2-U (A),
    # phase2_stream2 R2 ES (B). No recalibration between strides.
    def distance(q):
        if protocol == "A":
            return torch.cdist(q, bank, compute_mode="use_mm_for_euclid_dist_if_necessary")
        return torch.sqrt(torch.clamp(2. * (1. - (q @ bank.T.contiguous()).clamp(max=1.)), min=0.))

    with torch.inference_mode():
        rr = distance(bank)
        keep = torch.as_tensor(compute_macro_3b_keep_mask(rr, scale_mode="std"), device=device)
        if protocol == "A":
            ts = torch.as_tensor(ids, dtype=torch.long, device=device)
            tail = gpu_event_knn_chunk(rr, ts, delta_t=2*WINDOW, max_events=3)[:,2].cpu().numpy()
            mask = tail <= np.quantile(tail, 0.90)
            if mask.sum() < 5:
                mask[:] = True
            trim = torch.as_tensor(mask, device=device)
        del rr
        names = BASE + EXTRA if protocol == "A" else BASE
        out = {k: np.empty(len(ze)) for k in names}
        chunk = 2048 if protocol == "A" else 4096
        for i in range(0, len(ze), chunk):
            ix = slice(i,i+chunk)
            d = distance(torch.as_tensor(ze[ix], dtype=torch.float32, device=device))
            out[BASE[0]][ix] = d.topk(3,largest=False).values.mean(1).cpu().numpy()
            bm = torch.stack([d[:,lo:hi].min(1).values for lo,hi in pieces],1)
            out[BASE[1]][ix] = bm.sort(1).values[:,3].cpu().numpy()
            out[BASE[2]][ix] = d[:,keep].topk(3,largest=False).values.mean(1).cpu().numpy()
            if protocol == "A":
                events = gpu_event_knn_chunk(d, ts, delta_t=2*WINDOW, max_events=5)
                out[EXTRA[0]][ix] = events[:,:3].mean(1).cpu().numpy()
                out[EXTRA[1]][ix] = d[:,trim].topk(3,largest=False).values.mean(1).cpu().numpy()
                out[EXTRA[2]][ix] = events[:,4].cpu().numpy()
    return out


def point_aps(raw_scores, y, stride):
    from macro_defenses import WINDOW
    from sklearn.metrics import average_precision_score
    from tsbad_eval import distribute_strided_scores_to_points, distribute_patch_scores_to_points

    n_win = len(y) - WINDOW + 1
    starts = np.arange(0,n_win,stride)
    if starts[-1] != n_win - 1:
        starts = np.append(starts,n_win-1)
    result = {}
    for method, values in raw_scores.items():
        if stride == 1:
            pts = distribute_patch_scores_to_points(values, WINDOW, len(y))
        else:
            pts = distribute_strided_scores_to_points(values[starts], starts, WINDOW, len(y))
        result[method] = 100 * average_precision_score(y, pts)
    return result


def evaluate(protocol, split, rec, model, device):
    from macro_defenses import WINDOW
    from phase2_stream2_r2_chronos2_protoB import (
        prepare_protoB_series, SEEDS, MORPHS, RATES, inject_contamination, stable_file_hash,
        incremental_encode_dirty_bank, encode_chronos2_windows, load_series_csv,
    )
    fn = rec["file"]
    if protocol == "A":
        raw, y = load_series_csv(resolve_csv_path(rec))
        tr = rec["nominal_tr_index"]
        mid = tr + (len(y)-tr)//2
        history, x, labels = raw[tr:mid],raw[mid:],y[mid:]
    else:
        history, _, x, labels, donors = prepare_protoB_series("event_split", split, rec, None)
    n = len(history) - WINDOW + 1
    ids = np.linspace(0,n-1,min(n,2048),dtype=np.int64)
    z0 = encode_chronos2_windows(model, history, ids, device)
    ze = encode_chronos2_windows(model, x, np.arange(len(x)-WINDOW+1), device)
    def banks():
        if protocol == "A":
            yield "natural", 0, z0
        else:
            for morph in MORPHS[1:]:
                cidx = 1 + MORPHS.index(morph)*len(RATES) + RATES.index(.2)
                for seed in SEEDS:
                    rng = np.random.default_rng(seed*100003 + stable_file_hash(fn) + cidx*97)
                    dirty, mask = inject_contamination(history, donors, .2, morph, rng)
                    yield morph[:2], seed, incremental_encode_dirty_bank(model, device, history, z0, dirty, mask, ids)
    rows = []
    for morph, seed, bank in banks():
        raw_scores = scores(bank, ze, ids, device, protocol)
        for stride in (1,16):
            vals = point_aps(raw_scores, labels, stride)
            rows.append(dict(split=split, file=fn, source=rec["source_group"], C=rec["channels"], Ltr=len(history),
                             Lev=len(x), morph=morph, seed=seed, stride=stride, **vals))
    return rows


def run(records):
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(1)
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(.4, 11 * 2**30 / torch.cuda.get_device_properties(dev).total_memory), device=dev)
    model = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(dev),
                                             dtype=torch.bfloat16,local_files_only=True).model.eval()
    started = time.monotonic()
    for protocol in ("ES","A"):
        csv = OUT / f"stride_{protocol}.csv"
        work = [(p,s,r) for p,s,r in records if p == protocol]
        rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
        done = {(r["split"],r["file"]) for r in rows}
        for idx, (_,split,rec) in enumerate(work, start=1):
            if (split,rec["file"]) in done:
                continue
            rows += evaluate(protocol,split,rec,model,dev)
            tmp = csv.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp,index=False)
            tmp.replace(csv)
            if idx % 10 == 0 or idx == len(work) or protocol=="ES":
                print(f"{protocol} {idx}/{len(work)} {time.monotonic()-started:.1f}s "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)


def a_contrasts(panel):
    """Within-run Macro-3a minus each B1, marginal source-bootstrap intervals."""
    deltas = panel.loc[:,EXTRA].rsub(panel[BASE[1]],axis=0)
    groups = deltas.groupby(panel.source)
    sums = groups.sum()
    sizes = groups.size()
    n = len(sums)
    ids = np.random.default_rng(2027).integers(n,size=(10000,n))
    boots = sums.to_numpy()[ids].sum(axis=1) / sizes.to_numpy()[ids].sum(axis=1,keepdims=True)
    ci = np.percentile(boots,[2.5,97.5],axis=0)
    return pd.DataFrame({"baseline":EXTRA,"n":len(panel),"sources":n,
                         "3a_minus_baseline":deltas.mean().to_numpy(),
                         "positive_sources":(sums>0).sum().to_numpy(),
                         "ci_lo":ci[0],"ci_hi":ci[1]})


def es_sensitivity(panel):
    """Descriptive M2-minus-M3 gains on identical ES targets; one file per source."""
    rows = []
    for (split,stride), group in panel.groupby(["split","stride"]):
        by_source = group.groupby(["source","morph"])[list(BASE)].mean()
        delta = by_source.xs("M2",level="morph") - by_source.xs("M3",level="morph")
        for method in BASE[1:]:
            x = delta[method] - delta[BASE[0]]
            loo = (x.sum() - x) / (len(x) - 1)
            rows.append(dict(split=split, stride=stride, method=method, n=len(x),
                             M2_minus_M3_gain=x.mean(), positive_sources=(x>0).sum(),
                             min_loso=loo.min(), max_loso=loo.max()))
    return pd.DataFrame(rows)


def summarize(records):
    summary, drift = [], []
    for protocol in ("ES","A"):
        d = pd.read_csv(OUT/f"stride_{protocol}.csv")
        expected = {(s,r["file"]) for p,s,r in records if p==protocol}
        assert expected == set(zip(d.split,d.file))
        methods = list(BASE + EXTRA if protocol=="A" else BASE)
        assert not d.duplicated(["split","file","morph","seed","stride"]).any()
        assert np.isfinite(d[methods]).all().all()
        assert set(d.stride)=={1,16} and set(d.seed)==({0} if protocol=="A" else {2027,2028,2029})
        assert len(d)==len(expected)*(2 if protocol=="A" else 12)
        # Independent drift check against existing frozen cell APs.
        if protocol=="A":
            x = d[d.stride==1].set_index("file")
            old = pd.read_csv(AU).set_index("file")
            for k,original in zip((*BASE, EXTRA[2]),("dirty_3nn","p3a_B10_m4","p3b_std","b1_w2_ev5th")):
                gap = x[k] - old[original+"_AP"]
                assert gap.notna().all()
                drift.append(dict(protocol="A",stride=1,method=k,mean_pp=gap.mean(),
                                  mean_abs_pp=gap.abs().mean(),max_abs_pp=gap.abs().max()))
        else:
            es_sensitivity(d).to_csv(OUT/"stride_morphology.csv", index=False, float_format="%.8f")
            diffs = []
            for (sp,fn), grp in d[d.stride==16].groupby(["split","file"]):
                old = json.loads((ES/sp/Path(fn).with_suffix(".json")).read_text())["cells"]
                by_cell = {(cell["morph"][:2],cell["seed"]):cell["metrics"] for cell in old if cell["rho"]==.2}
                for _,r in grp.iterrows():
                    orig = by_cell[r.morph, r.seed]
                    diffs.append({k:r[k]-100*orig[k]["AP"] for k in BASE})
            for k, gap in pd.DataFrame(diffs).items():
                drift.append(dict(protocol="ES",stride=16,method=k,mean_pp=gap.mean(),
                                  mean_abs_pp=gap.abs().mean(),max_abs_pp=gap.abs().max()))
        avg = d.groupby(["split","morph","stride","source","file"],as_index=False)[methods].mean()
        for (sp,morph,stride),g in avg.groupby(["split","morph","stride"]):
            row = dict(protocol=protocol, split=sp, morph=morph, stride=stride, n=len(g), sources=g.source.nunique())
            row.update(g[methods].mean().to_dict())
            row["delta_3a"] = row[BASE[1]] - row[BASE[0]]
            row["delta_std"] = row[BASE[2]] - row[BASE[0]]
            summary.append(row)
            if protocol=="A":
                compare = a_contrasts(g)
                compare["stride"] = stride
                compare.to_csv(OUT/f"stride_b1_s{stride}.csv", index=False, float_format="%.8f")
    differences = pd.DataFrame(drift)
    differences.to_csv(OUT/"stride_drift.csv",index=False,float_format="%.8f")
    print(differences.to_string(index=False))
    table = pd.DataFrame(summary)
    table.to_csv(OUT/"stride_summary.csv",index=False,float_format="%.8f")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",choices=["raw","summarize"],default="summarize")
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    chosen = select()
    if args.mode=="raw":
        run(chosen)
    summarize(chosen)

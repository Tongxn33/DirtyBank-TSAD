#!/usr/bin/env python3
"""
Build clean-room DATA_MANIFEST.json for dirty_bank_tsad_benchmark using ONLY raw_symlinks paths
(no legacy project paths or metadata).
"""
from __future__ import annotations

import json
from pathlib import Path

import hashlib
import os
import re

REPO_ROOT = Path(__file__).resolve().parent.parent
DST_MANIFEST = REPO_ROOT / "data" / "CLEAN_MANIFEST.json"
EVA_ALLOWLIST = REPO_ROOT / "data" / "official_eva_files.json"
TSBAD_DATA_DIR = Path(os.environ.get("TSBAD_DATA_DIR", str(REPO_ROOT / "data" / "TSB-AD")))


def _load_eva_allowlist() -> dict[str, set[str]]:
    """Load exact official TSB-AD-U / TSB-AD-M Evaluation file allowlists (excludes Tuning files)."""
    if EVA_ALLOWLIST.exists():
        raw = json.loads(EVA_ALLOWLIST.read_text())
        return {k: set(v) for k, v in raw.items()}
    # Fallback: check upstream TSB-AD File_List CSVs if TSBAD_UPSTREAM_DIR is set
    up = os.environ.get("TSBAD_UPSTREAM_DIR", "").strip()
    if up:
        import pandas as pd
        res: dict[str, set[str]] = {}
        for sp, csv_name in [("U_Eva", "TSB-AD-U-Eva.csv"), ("M_Eva", "TSB-AD-M-Eva.csv")]:
            cand = Path(up) / "Datasets" / "File_List" / csv_name
            if cand.exists():
                df = pd.read_csv(cand)
                col = df.columns[0]
                res[sp] = set(df[col].astype(str).tolist())
        if len(res) == 2:
            return res
    if DST_MANIFEST.exists():
        prev = json.loads(DST_MANIFEST.read_text())
        return {sp: {r["file"] for r in recs} for sp, recs in prev.get("splits", {}).items()}
    return {}


def build_from_tsbad_dir(data_dir: Path) -> dict:
    """Scan standard TSB-AD-U / TSB-AD-M directories and build CLEAN_MANIFEST.json (strictly official Eva splits)."""
    import numpy as np
    import pandas as pd

    allowlist = _load_eva_allowlist()
    clean = {"splits": {}}
    for sp, sub in [("U_Eva", "TSB-AD-U"), ("M_Eva", "TSB-AD-M")]:
        sp_dir = data_dir / sub
        if not sp_dir.exists():
            continue
        allowed = allowlist.get(sp)
        items = []
        for p in sorted(sp_dir.glob("*.csv")):
            fn = p.name
            if allowed is not None and fn not in allowed:
                continue
            m_tr = re.search(r"_tr_(\d+)_", fn)
            if not m_tr:
                continue
            df = pd.read_csv(p)
            y = df.iloc[:, -1].to_numpy(dtype=np.int64)
            C = df.shape[1] - 1
            parts = fn.split("_")
            src_grp = parts[1] if len(parts) > 1 else "unknown"
            tr_idx = int(m_tr.group(1))
            items.append({
                "file": fn,
                "dataset": sub,
                "split": sp,
                "source_group": src_grp,
                "rel_path": f"{sub}/{fn}",
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "length": int(len(y)),
                "channels": int(C),
                "nominal_tr_index": tr_idx,
                "prefix_anomaly_points": int(y[:tr_idx].sum()),
                "full_anomaly_points": int(y.sum()),
                "full_anomaly_ratio": float(y.mean()),
                "full_has_two_classes": bool(0 < y.sum() < len(y)),
            })
        clean["splits"][sp] = items
    return clean


def main():
    clean = build_from_tsbad_dir(TSBAD_DATA_DIR)
    DST_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    DST_MANIFEST.write_text(json.dumps(clean, indent=2))
    print(f"[CLEAN MANIFEST WRITTEN] {DST_MANIFEST} ({ {k: len(v) for k, v in clean['splits'].items()} })")


if __name__ == "__main__":
    main()

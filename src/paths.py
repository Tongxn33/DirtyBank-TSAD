#!/usr/bin/env python3
"""
Portable, anonymous path resolution for the Dirty-Bank TSAD Benchmark.

All external directories are resolved via environment variables with clean
relative fallbacks inside the repository so zero machine-specific paths or
usernames appear anywhere in the codebase.

Environment variables (optional; only required when re-running raw data sweeps):
  TSBAD_UPSTREAM_DIR : Path to official upstream TSB-AD repository checkout
  TSBAD_DATA_DIR     : Path to directory containing TSB-AD-U / TSB-AD-M CSV files
  PAANO_SRC_DIR      : Path to official upstream PaAno source checkout
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
CLEAN_MANIFEST = DATA_DIR / "CLEAN_MANIFEST.json"
PYTHON_BIN = sys.executable


def get_tsbad_upstream_dir() -> Path:
    env = os.environ.get("TSBAD_UPSTREAM_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    local_third_party = REPO_ROOT / "third_party" / "TSB-AD"
    if local_third_party.exists():
        return local_third_party
    return local_third_party


def get_paano_src_dir() -> Path:
    env = os.environ.get("PAANO_SRC_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return REPO_ROOT / "third_party" / "PaAno"


def get_chronos2_dir() -> Path:
    env = os.environ.get("CHRONOS2_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return REPO_ROOT / "third_party" / "chronos-2"


def get_tsbad_data_dir() -> Path:
    env = os.environ.get("TSBAD_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return DATA_DIR / "TSB-AD"


def resolve_csv_path(rec: dict) -> Path:
    """Resolve a series CSV path from manifest record using TSBAD_DATA_DIR or relative path."""
    if "rel_path" in rec and rec["rel_path"]:
        cand = get_tsbad_data_dir() / rec["rel_path"]
        if cand.exists():
            return cand
    if "csv_path" in rec and rec["csv_path"]:
        p = Path(rec["csv_path"])
        if p.exists():
            return p
    # Fallback: search by filename inside TSBAD_DATA_DIR
    fn = rec["file"]
    data_root = get_tsbad_data_dir()
    for sub in ("TSB-AD-U", "TSB-AD-M", "TSB-AD-U/TSB-AD-U", "TSB-AD-M/TSB-AD-M", "U_Eva", "M_Eva", ""):
        cand = data_root / sub / fn if sub else data_root / fn
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate CSV '{fn}'. Please set TSBAD_DATA_DIR to the TSB-AD dataset root."
    )

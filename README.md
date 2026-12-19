# DirtyBank-TSAD

**Benchmarking Time-Series Anomaly Detection with Contaminated Reference Banks**

How much accuracy does a nearest-neighbor detector lose when its history contains earlier faults? This benchmark compares two sources of contamination on the same 213 TSB-AD files. We fix the test suffix, injection positions and sampled reference starts. We then measure which injected windows become neighbors and how filtering affects clean and contaminated histories.

[Complete experiment archive](https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/v1.0.2) · [Run instructions](REPRODUCTION.md) · [Injection protocol](INJECTION_PROTOCOL.md) · [Data and models](docs/resources.md) · [File provenance](NOTICE.md)

## Start with one question

| Goal | Start here | Requirements |
| --- | --- | --- |
| Check the 18 AP differences in Figure 1 and Table 2(a) | Run `python3 scripts/check_paired.py` in this checkout | Python 3.11 standard library |
| Verify the 5,751 injected histories | Run the [injection check](INJECTION_PROTOCOL.md#replaying-the-experiment) in this checkout | Main Python environment, CPU |
| Redraw the [five manuscript figures](REPRODUCTION.md#manuscript-and-figures) | Run `python src/render_approved_figures.py` in the complete archive | CPU, main Python environment and local fonts |
| Check stored scores, intervals and manuscript numbers | Download the complete archive and run `--quick` | Linux, CPU and the main Python environment |
| Rerun from raw time series and model weights | Follow [the full experiment steps](REPRODUCTION.md#run-the-raw-pipeline) in a separate copy | External resources, a CUDA GPU and a C++17 compiler with OpenMP |

## Recompute the main differences

```bash
git clone --branch v1.0.2 --depth 1 https://github.com/Tongxn33/DirtyBank-TSAD.git
cd DirtyBank-TSAD
python3 scripts/check_paired.py
```

The script pairs the saved EventSplit and CrossSeries scores by file and seed, averages the three seeds per file and checks all 18 cells against [the archived estimates](results/v6/controls/sensitivity.csv). It prints the unfiltered AP gap and the change in that gap after 3b-std filtering. The last two columns give equal weight to each source or omit SVDB. All differences are in percentage points.

Expected last line for this snapshot

```text
Verified 18 cells, 213 targets, AP gap range 3.70 to 10.06 pp.
```

A positive gap means that the unfiltered detector scored higher with rescaled peer faults. A positive reduction means that filtering narrowed the gap. A filter can narrow the gap while lowering AP on both histories. See the [paired definitions, uncertainty and source effects](results/final/paired/README.md).

## Rebuild the evidence from archived measurements

On the [release page](https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/v1.0.2), save **DirtyBank-TSAD-v1.0.2.tar.gz** and **SHA256SUMS** in an empty directory. Use the named attachment for this step. The checkout and GitHub's automatic source archives include the injection records but omit other runs required by `--quick`. The separate analysis ZIP is a convenience copy of the summary tables.

```bash
grep '  DirtyBank-TSAD-v1.0.2.tar.gz$' SHA256SUMS | sha256sum -c -
tar -xzf DirtyBank-TSAD-v1.0.2.tar.gz
cd DirtyBank-TSAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce_tables_and_figs.sh --quick
```

After dependency installation, this path runs offline without CUDA or model weights. Use a writable copy. The driver regenerates summaries, checks the published figure inputs and runs the manuscript verifiers. It prints `=== REPRODUCTION COMPLETE ===` on success. The raw experiment path can reuse completed jobs, so follow [cache behavior](REPRODUCTION.md#cache-behavior) for an independent run.

## Locate a result

| Paper item | Evidence and computation |
| --- | --- |
| Figure 1, Algorithm 1, Tables 1–2 | [Worked example](src/paired_figure/README.md), [paired score export](results/stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv), [inference](results/final/paired/inference.csv), [filter effects](results/final/paired/filters.csv) |
| Tables 3–4 | [Within-export comparisons](results/v6/batch/README.md), [batch drift](results/final/batch/README.md), [database baseline mapping](REPRODUCTION.md#reading-the-results) |
| Figures 2–3, Table 5 | [Sweep endpoints](results/revision/b_table5.csv), [actual exposure](results/final/exposure/README.md), [crossing behavior](results/final/diagnostics/README.md) |
| Table 6 and Panels 1–3 | [Training and bank effects](results/revision/b_table6.csv), [query behavior and event reuse](results/v6/reuse/README.md), [placement](results/evidence/placement.csv), [additional comparator](results/v6/extra/README.md) |
| Figure 4 and Tables 7–8 | [Timing rounds](results/revision/timing_rounds.csv), [timing summary](results/revision/timing.json), [SWaT checks](results/v6/controls/README.md) |
| Panel 4 | [Raw trials](results/revision/ann_runs.csv), [per-batch differences](results/revision/ann_deltas.csv), [summary](results/revision/ann_summary.csv). Select `IVFFlat` and `HNSWFlat` for the [six reported comparisons](REPRODUCTION.md#panel-4). |
| Figure 5 and Table 9 | [Scaler comparison](results/revision/scaler_table9.csv), [paired Prefix HB replay](results/v6/extra/README.md) |

Release [v1.0.2](https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/v1.0.2) includes the [v13 manuscript source](paper_vldb2027/VLDB-Template-main/main.tex), all [five vector figures](paper_vldb2027/VLDB-Template-main/figures/approved_v1/) and their [rendering code](src/render_approved_figures.py). The manuscript check now recognizes the revised description of the 95% intervals for changes in filter margins. The measurements and analysis tables are unchanged. The directory name `results/v6/` identifies the analysis version. See [validation scope](docs/validation.md) for the tested paths, machine-dependent results and limitations.

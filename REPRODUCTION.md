# Reproducing DirtyBank-TSAD V1

Start with the [result index](RESULTS.md) and [configuration map](PROTOCOL.md). The primary comparison uses the first logged run with one eligible peer per digest. The singleton-first run and historical scores are sensitivity checks. Use the top-level results for Figure 1, Table 2(a) and the matched comparisons in Section 5.

## Quick check

From the Git checkout, analysis ZIP or complete archive, run `python3 -I -S scripts/check_paired.py`. It needs only Python 3.10 or later. It reads `recorded/results/revision2/B_seeds.csv`, matches ES and CS by track, split, placement, target, rate and seed, and averages the three seeds within each file. It checks equal-file and equal-source estimates as well as the extremes after dropping a source. The M1 comparison uses the three pairs of AP columns in `results/tables/M1_seeds.csv`. See [the validation notes](docs/validation.md) for expected values.

## Run the offline checks

Use the named [experiment archive](https://github.com/Tongxn33/DirtyBank-TSAD/releases/download/V1/DirtyBank-TSAD-V1.tar.gz) and the [release checksums](https://github.com/Tongxn33/DirtyBank-TSAD/releases/download/V1/SHA256SUMS). The [setup commands](README.md#rebuild-the-evidence-from-archived-measurements) verify the download and create a virtual environment. Extract it in a clean directory, separate from any Git checkout.

The command `bash run.sh verify` verifies both manifests, unpacks the shared inputs and recomputes 47 CSVs from recorded measurements. It then rebuilds the 22 files in `results/tables/`. CSV comparisons use absolute tolerance 2e-8 and relative tolerance 1e-9 when bytes differ. The script prints its working directory, including `core/recomputed/results/revision2/` and `tables/`. To choose it explicitly, set `WORK` to a new absolute path outside the extracted package. Set `PY2` to select a different Python executable. Leave Python assertions enabled.

The Git checkout contains the programs and summary tables. The complete archive adds per-run measurements, fitted-model identifiers, donor manifests, pruning masks and frozen dependencies. The file inside `recorded/inputs/` is a fixed input used by the scripts. Do not replace it with the external archive of the same name.

## Run the raw pipeline

Prepare the [datasets, environments and upstream models](recorded/EXECUTION.md) before running the following commands in the complete archive. Set the paths to absolute locations. The driver runs sequentially on one visible CUDA device.

```bash
export PY1=/path/to/paano-environment/bin/python
export PY2=/path/to/chronos-environment/bin/python
export PAANO_SRC_DIR=/path/to/PaAno
export CHRONOS2_DIR=/path/to/chronos-2
export TSBAD_DATA_DIR=/path/to/TSB-AD-datasets
export TSBAD_UPSTREAM_DIR=/path/to/TSB-AD
export WORK=/path/to/new/raw-run
unset FIT_DIR
CUDA_VISIBLE_DEVICES=0 bash run.sh raw
```

The public workflow trains 1,848 R1 encoders from scratch and recomputes Chronos-2 embeddings from the specified snapshot. It evaluates the matched arms and runs the waveform control. The release contains the recorded scores, seeds and fit identifiers. Fitted R1 weights are excluded. A fresh fit may produce different scores, so use the saved measurements when checking the paper's exact estimates. Obtain the original CSVs and external models separately from their providers.

## Cache behavior

Never reuse the same `WORK` directory for raw and offline checks. To resume a raw run, use the same inputs, configuration and work directory. For an independent run choose a fresh directory. Raw outputs include `core/recomputed/`, `paired/`, `m1/` and `tables/`. Full-cohort sweeps and systems timings are separate measurements. The embedded archive under `recorded/inputs/` includes their code and configuration. Its original quick checks apply only to that dependency.

## Manuscript and figures

The public [LaTeX source](paper_vldb2027/VLDB-Template-main/main.tex) omits the author block. It includes the same five PDFs as the submitted manuscript. Compile a copy with the following commands.

```bash
cd paper_vldb2027/VLDB-Template-main
latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex
```

Use the top-level driver in the full archive to redraw Figure 1. The renderer uses the NEK 283 example, the NEK 279 peer and the 18 file-weighted estimates at 20% from `B_tests.csv`. Provide Matplotlib 3.10.7, pandas and local copies of Times New Roman, Arial and Cambria Math. Run in the complete archive root.

```bash
export PVLDB_FONT_DIR=/path/to/fonts
bash run.sh figure
```

The script prints its output directory. To redraw Figures 2–5 from the frozen full-cohort and systems measurements, use a separate working copy with the original renderer and its dependencies.

```bash
base=$(mktemp -d)
tar -xzf recorded/inputs/DirtyBank-TSAD-V1.tar.gz -C "$base"
(cd "$base/DirtyBank-TSAD" && python3 src/render_approved_figures.py 2 3 4 5)
```

Use the top-level Figure 1 for the logged comparison. The embedded renderer's Figure 1 uses the archived analysis. Font files are external inputs. See [provenance](NOTICE.md).

## Reading the results

Read the [result index](RESULTS.md) for the primary estimates and [measurement index](recorded/RESULTS.md) for chronological comparisons, raw records, controls and audits. The nested input contains the complete scan and system workloads. Its historical manuscript, table numbering and checks apply only to the frozen inputs.

### Panel 4

The index comparison uses the IVFFlat and HNSWFlat rows of `results/revision/ann_summary.csv` in the embedded input. The trial-level records and changes are in `ann_runs.csv` and `ann_deltas.csv` beside it. Matching a cleaning mask and recovering a query's nearest neighbors are separate tests.

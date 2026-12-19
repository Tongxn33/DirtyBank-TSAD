# Validation of v1.0.2

This release pairs the v13 manuscript and its five figures with the existing V6 analysis results. The checkout, analysis ZIP and complete archive serve different purposes.

| Check | Input | Expected result |
| --- | --- | --- |
| `python3 -I -S scripts/check_paired.py` | Git checkout, Python standard library | 213 targets, 18 AP differences from 3.70 to 10.06 percentage points, and checks of the 3b-std reductions |
| `python src/evidence_injections.py --check` | Checkout with the main environment | Compares 5,751 reconstructed histories and 40,257 slots with archived records, including 17,253 scores |
| `python -B src/paired_figure/check_inputs.py --check` | Checkout with NumPy | NEK 283 example, 18 contrasts and 36 interval endpoints from 225 source rows |
| `python src/v6_verify.py` | Checkout with the main environment | Donor controls, within-export comparisons, reuse matching, Panel 3, Table 9 and SWaT checks |
| `bash reproduce_tables_and_figs.sh --quick` | Named release tarball in a writable directory | Rebuilds summaries and comparison plots. The manuscript verifiers report 2,053 numerical checks with zero mismatches and 757 consistency checks, followed by the V6 checks |
| `python scripts/check_compiler.py` | GNU C++17 and OpenMP | Builds and loads a temporary shared library |
| [Redraw the figures](../REPRODUCTION.md#manuscript-and-figures) | Complete archive, Python environment and local fonts | Five PDFs and PNGs in `results/approved_figures/` |
| [Manuscript compilation](../REPRODUCTION.md#manuscript-and-figures) | Checkout and LaTeX | 13 pages with the five supplied figures |

## Checks for this release

The title, text from the abstract onward, references and five supplied PDFs match the v13 manuscript. The public source omits the author metadata. The NEK example, paired data, per-run measurements and analysis tables are unchanged from the preceding release.

The ranking check in [final_checks.py](../src/final_checks.py) accepts both phrasings of the interval result. It checks the counts against the [cell-level estimates](../results/final/paired/rankings.csv). The mean filter margin reverses in 11 of 18 cells. For nine of those 11 changes in margin, the 95% interval excludes zero. Three pass Holm correction across all 18 tests.

The five figures and their rendering code are unchanged. In the original export environment, the PDFs regenerated from the archived measurements matched the supplied files byte for byte. The Python 3.11 environment also rendered all five. Figures 1 and 5 can be drawn from the checkout alone.

The [injection check](../INJECTION_PROTOCOL.md#replaying-the-experiment) also runs from the checkout, which includes 267 EventSplit runs and 213 query files. The [Panel 4 instructions](../REPRODUCTION.md#panel-4) link the 20 trial rows, both distance baselines and all six reported comparisons.

## Interpreting these checks

The offline replay uses a fresh working directory with CUDA disabled, an isolated home directory and an existing Python 3.11 environment. It validates reported aggregates against archived records. It cannot establish the performance of a freshly trained model, reproduce machine-specific latencies or certify the upstream data license.

A separate [data check](resources.md#check-the-local-data) verifies original CSV bytes against manifest SHA-256 values and recomputes channel order signatures. The branch starting at raw data with `--full` requires the external inputs, GPU and toolchain in the [setup guide](resources.md). This release check did not rerun full GPU training or Chronos-2 inference. Some Table 3 contrasts lack paired records within the same scoring export. The [batch notes](../results/v6/batch/README.md) explain those entries.

## What the files contain

- The [Git tree](../README.md) provides code, the complete paper source for checking results, manifests, selected score exports, and the main analysis tables. The author metadata is omitted in this artifact copy. Local authors can supply `authors.tex` next to `main.tex`. The scientific text, references and the five approved figures are preserved.
- The release tarball adds the remaining per-run CSV and JSON records required for `--quick`. The driver writes derived reports and figures into the working copy. Older manuscript page renders, preview plots and working notes are excluded. Packaging changes include a compiler probe, a working-directory fix for a subprocess, a local-path check that accepts the repository URL and an early explanation when the archived records are missing.
- The analysis ZIP mirrors `results/final/` and `results/v6/` for readers inspecting tables. Relative links to code and other evidence resolve in the repository or the complete tarball.
- `SHA256SUMS` covers the two release attachments. Verify both with `sha256sum -c SHA256SUMS` in the download directory, or use the [single-file check](../README.md#rebuild-the-evidence-from-archived-measurements).

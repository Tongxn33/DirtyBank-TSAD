# DirtyBank-TSAD

**Benchmarking Time-Series Anomaly Detection with Contaminated Reference Banks**

[Download V1](https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/V1) · [Experiment map](PROTOCOL.md) · [Results](RESULTS.md) · [Reproduction guide](REPRODUCTION.md) · [Data and models](recorded/EXECUTION.md) · [Validation](docs/validation.md)

How much does the choice of historical faults affect a nearest-neighbor detector? We compare replay of earlier events from the same series (ES) with injection of rescaled peer events (CS). Each pair shares its test suffix, injection slots and sampled reference positions. The primary comparison uses 213 targets and the first fully logged run with one eligible peer per file digest.

## Check Figure 1 and Table 2(a)

Run the following commands with Python 3.10 or later. This check uses only the standard library and the saved per-seed scores. If you already extracted the experiment archive, run the last command from its root.

```bash
git clone --depth 1 --branch V1 https://github.com/Tongxn33/DirtyBank-TSAD.git
cd DirtyBank-TSAD
python3 scripts/check_paired.py
```

The script checks the target and seed sets, computes the mean CS minus ES average precision (AP) gap, and verifies how 3b-std changes it under file and source weighting. It also checks the results of the waveform control in Section 5.2. All differences below are in percentage points.

```text
5%: 18 gaps, 0.44 to 7.36 pp
20%: 18 gaps, 3.70 to 10.06 pp
M1 U, original / matched / RMS (pp): 8.70 / 8.50 / 0.43
M1 M, original / matched / RMS (pp): 2.77 / 2.33 / 0.38
Verified 213 targets, 36 paired cells and 6 M1 means.
```

A positive gap means that AP is higher under CS. A positive reduction means the filter narrows this gap. Both protocols can lose AP even when the gap narrows.

## Choose a download

| Goal | Files from [V1](https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/V1) | Requirements |
| --- | --- | --- |
| Inspect results or run the check above | [Analysis ZIP](https://github.com/Tongxn33/DirtyBank-TSAD/releases/download/V1/DirtyBank-TSAD-analysis-V1.zip) or a Git checkout | Python standard library |
| Recompute the reported intervals, controls and summary tables offline | [Complete archive](https://github.com/Tongxn33/DirtyBank-TSAD/releases/download/V1/DirtyBank-TSAD-V1.tar.gz) and [SHA256SUMS](https://github.com/Tongxn33/DirtyBank-TSAD/releases/download/V1/SHA256SUMS) | Linux, Python 3.10, NumPy and pandas |
| Redraw Figure 1 | Complete archive and [figure instructions](REPRODUCTION.md#manuscript-and-figures) | Matplotlib and local fonts |
| Run from the original series | Complete archive and [external inputs](recorded/EXECUTION.md) | CUDA and separate model environments |

## Rebuild the evidence from archived measurements

Download `DirtyBank-TSAD-V1.tar.gz` and `SHA256SUMS` into a new directory. Only the named archive contains all per-run measurements. The Git checkout and automatic GitHub source archives support the quick check above.

```bash
grep '  DirtyBank-TSAD-V1.tar.gz$' SHA256SUMS | sha256sum -c -
tar -xzf DirtyBank-TSAD-V1.tar.gz
cd DirtyBank-TSAD
python3.10 -m venv ../bank-check-env
source ../bank-check-env/bin/activate
python -m pip install -r requirements-check.txt
bash run.sh verify
```

After dependency installation, verification runs offline on a CPU. It checks the manifests and rebuilds 47 CSVs and 22 additional outputs in a separate directory. No raw series or weights are needed. The [raw workflow](REPRODUCTION.md#run-the-raw-pipeline) trains R1 from scratch. Fitted R1 weights are not distributed. Fresh fits can change AP on individual files.

## Locate a result

| Paper item | Main evidence |
| --- | --- |
| Figure 1 and Table 2(a) | [File and source means, intervals and Holm decisions](results/tables/primary_cells.csv) · [Source composition](results/tables/primary_sources.csv) · [Omit one source](results/tables/primary_omit.csv) |
| Tables 3 and 7 | [Chronological means](recorded/results/revision2/A_means.csv) · [Fixed comparator](recorded/results/revision2/A_fixed.csv) · [Reselection](recorded/results/revision2/A_reselection.csv) |
| Sections 5 and 5.1 | [Exposure and restrictions](results/tables/primary_restrictions.csv) · [Paired filter effects](results/tables/paired_effects.csv) · [Random pruning](recorded/results/revision2/B_control_tests.csv) · [Ranking changes](results/tables/paired_margins.csv) |
| Section 5.2 | [Waveform design](DESIGN.md) · [Duration and RMS controls](results/tables/M1_effects.csv) · [Similarity](results/tables/M1_similarity.csv) |
| Remaining figures, tables and panels | [Experiment map](PROTOCOL.md) · [Result index](RESULTS.md) · [Additional measurements](recorded/RESULTS.md) |

The [manuscript source](paper_vldb2027/VLDB-Template-main/main.tex) and [five vector figures](paper_vldb2027/VLDB-Template-main/figures/approved_v1/) accompany the checkout and complete archive. The public source omits the submission author block. See [file provenance](NOTICE.md) for data and third-party terms.

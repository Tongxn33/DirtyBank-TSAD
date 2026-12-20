# Additional controls for comparator coverage and scaler refitting

The two scripts below run from the artifact root. Without flags they require
Python, pandas and NumPy. They consume saved scores and write only within
this directory.

## Enlarging the traditional candidate set

Run `python -B src/v6_extra_event.py` to reproduce `event3nn_panel3.csv`.
For Panel 3, the existing R1 DirtyEnc replay scores all eight candidates
against the same fitted model within each of the 2,403 combinations of file,
placement and seed. The script reads `results/revision/dirty_cells.csv`,
averages three seeds per file, and compares the seven candidates available
in Table 5 with the same seven plus Event-3NN. It uses the names from
`revision_dirty_stats.py`. Here `B1_3NN` denotes Event-3NN and `SelfTrim`
denotes B1-SelfTrim. For digest weighting it averages the files within each
source and SHA-256 group first. The complete table reports both weightings.

For candidate set size k, `delta{k}` is 3b-std AP minus the greatest mean
candidate AP, in percentage points. The `ci` columns hold the winning
candidate fixed. The `reselect` columns choose the best candidate again
inside each bootstrap draw. Both use the same 10,000 whole-source draws
with replacement (NumPy default generator, seed 2027) and marginal
percentile intervals. The program checks all contrasts against
`results/revision/dirty_contrasts.csv`. This is a descriptive analysis
of the existing retraining experiment.

The original 0–20% CleanEnc sweeps in Table 5 and the operator timings
in Table 7 did not export Event-3NN scores or timings. These settings
differ from Panel 3 in training or in workload. No entry is copied
between them.

## Table 9, Prefix HB in the RD cohort

Run `python -B src/v6_extra_prefix.py` to check the file identities in
`prefix_unique.csv` and regenerate `prefix_files.csv` and `prefix_summary.csv`.
The original A4.1 export recorded the Prefix HB AP contrast but omitted its
VUS-PR counterpart. This supplement recomputes both sides of the RD
contrast on CPU. It keeps the A4.1 AP columns for a drift check.

For a new raw replay use the data and TSB-AD environment variables
documented at the project root, the Python dependencies of the original
A4.1 script, and a Linux x86-64 host with GNU C++ and OpenMP. Run
`python -B src/v6_extra_prefix.py --score --threads 8`. The optional
`--work DIR` saves one JSON checkpoint per content hash and nominal split.
Use an empty work directory for an independent replication. The script
compiles its small direct-distance kernel in a temporary directory. The
kernel checks its three-neighbor means on synthetic arrays with ties and
three dimensionalities against NumPy float64 distances before raw scoring.

The RD population has 114 files from 15 sources. The 98 distinct
SHA-256 and nominal-split pairs are evaluated once apiece, then expanded
to their original file weights. The two arms share historical window
starts and query windows. Each arm uses the original label-free Prefix HB
routing on its fitting points. The first fits on all historical points,
the second on the labeled normal subset. Both use the same OrCB bank
obtained by uniformly resampling at most 2,048 original clean starts.
The six histories without clean windows retain the original sampled
starts under both fits. Window length is 96 and stride is one. Coordinates
are clipped at ±10^6 before window extraction. Distances are direct
float32 Euclidean distances with no norm expansion, with three-neighbor
averaging followed by pointwise aggregation. The VUS-PR evaluator uses
250 thresholds and the original period estimator. The CPU reduction order
may differ from that of the original CUDA kernels.

The `delta` columns are normal-fit minus all-history-fit OrCB scores.
`AP_delta_drift` compares this new AP difference with the archived A4.1 AP
difference. `AP_same_drift` compares the all-history-fit OrCB AP across runs.
All AP and VUS-PR scores are on the 0–100 scale, so differences are in
percentage points. The rest of Table 9 retains the archived A4.1 and
scaler-poisoning scores. No test of CPU versus GPU performance is intended.

The archived CPU replay used Python 3.10.12, NumPy 2.2.6, pandas 2.3.3,
SciPy 1.15.3, scikit-learn 1.7.2, GNU C++ 11.4.0 and TSB-AD commit
`303dffb`. The upstream `TSB_AD/evaluation/basic_metrics.py` SHA-256 was
`1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707`.
Files were scheduled concurrently (one worker with 24 OpenMP threads and
two with 9 each). A single worker can reproduce the same analysis. Threads
divide query windows. Both scaling arms for a given file run in the same
worker. The reported accuracy values do not use wall-clock time.

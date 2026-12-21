# Benchmarking Time-Series Anomaly Detection with Contaminated Reference Banks

This component supplies the chronological runs and matched controls. Start from the [top-level instructions](../README.md) and [result index](../RESULTS.md) to reproduce the paper. The commands below only run this component.

* On 403 chronological splits, how do all filters compare to the strongest traditional candidate when they share input vectors, fits and numerical settings?
* On 213 common test suffixes, do the donor gaps persist at 5% and when no peer event can touch any scored suffix?
* Does 3b-std improve on random pruning at exactly the same retained budget, globally or within each time block?

[Experiment map and definitions](PROTOCOL.md) · [Execution and provenance](EXECUTION.md) · [Measurement index](RESULTS.md)

## Verify saved measurements offline

Use Linux, Bash and Python 3.10 with NumPy 2.2.6 and pandas 2.3.3. No series, GPU, weights or network are necessary. The script verifies the package checksums, extracts the frozen inputs and recomputes the summaries in a new working directory.

```bash
python3 -m pip install -r requirements-check.txt
bash run.sh verify
```

Set `PY2` to an absolute Python executable to use another environment. The script prints its working directory. To keep the results in a named location, set `WORK=/absolute/new/check`. The verification reads per-fit metrics, executed manifests, masks and the historical paired evidence. It verifies event and suffix restrictions and independently regenerates random masks, file and source averages, resampling intervals, baseline reselection, paired differences and sign-flip tests. CSV comparisons use absolute tolerance 2e-8 and relative tolerance 1e-9 where byte-level comparison fails.

The offline check starts from measured AP and VUS-PR and saved boundary, clipping and coverage records. Recomputing those measurements from time series requires the raw run below. The old score export and its inferred donor assignments are separate kinds of evidence.

## Run from raw signals

Use a fresh working directory. See [execution notes](EXECUTION.md) for the two Python environments, hashes of external model inputs and R1 training settings. Make the following paths absolute. The input archive includes the original `docs/resources.md` with acquisition links, checksums and dataset layout.

```bash
export PY1=/path/to/paano-environment/bin/python
export PY2=/path/to/chronos-environment/bin/python
export PAANO_SRC_DIR=/path/to/PaAno
export CHRONOS2_DIR=/path/to/chronos-2
export TSBAD_DATA_DIR=/path/to/TSB-AD-datasets
export TSBAD_UPSTREAM_DIR=/path/to/TSB-AD
export WORK=/path/to/fresh/raw-run
unset FIT_DIR
CUDA_VISIBLE_DEVICES=0 bash run.sh raw
```

One 24 GiB GPU can run the stages in sequence. Keep substantial scratch space for uncompressed arrays, embeddings and point scores. A completed record is used again on restart, so change `WORK` to run an independent replicate. Do not launch several copies of the entire driver in one directory. The experiment used multiple GPU workers with per-record locks. The driver serializes these stages for portability.

## Interpreting the files

The analysis code is in `src/` and the measurements are in `results/revision2/`. `inputs/DirtyBank-TSAD-V1.tar.gz` is the immutable historical release used for imports, original scores and all unchanged paper items. It contains its own manuscript and validation instructions for that snapshot. This directory supplies Table 3 and the AP column of Table 7. For Figure 1, Table 2(a) and the matched analyses, follow the [top-level result index](../RESULTS.md). Original data, upstream model source and public model weights remain with their providers.

The archive records the author-side scientific revision. No external submission system or repository is updated by these commands.

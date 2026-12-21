# Data, software and model inputs

Use the [checkout](../README.md) for a direct check of the paired AP results. The named release tarball includes all saved runs needed for the offline workflow. Neither path downloads a model or contacts a data provider during verification.

## Reconstruct the inputs for a raw run

Start from a separate working copy. Keep downloads outside the repository. The [manifest](../data/CLEAN_MANIFEST.json) records file names, split membership, channel counts and SHA-256 digests. The [evaluation lists](../data/official_eva_files.json) specify the inputs. Retain original line endings and column order.

| Environment variable | Source | Local contents |
| --- | --- | --- |
| `TSBAD_UPSTREAM_DIR` | [TSB-AD at 303dffb](https://github.com/TheDatumOrg/TSB-AD/tree/303dffb) | Checkout containing `TSB_AD/evaluation/basic_metrics.py` |
| `TSBAD_DATA_DIR` | [U series](https://www.thedatum.org/datasets/TSB-AD-U.zip) and [M series](https://www.thedatum.org/datasets/TSB-AD-M.zip) from [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) | Parent of `TSB-AD-U/` and `TSB-AD-M/` containing the CSV files |
| `PAANO_SRC_DIR` | [PaAno](https://github.com/jinnnju/PaAno) | Checkout containing `model.py` and `utils/utils.py` |
| `CHRONOS2_DIR` | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) | Local model snapshot including `config.json` and weight files. Download the actual binaries. Git LFS pointers alone will fail. |

For the reported runs, compare local files against the SHA-256 digests in the staging records inside the complete archive. See [execution environments and provenance](../recorded/EXECUTION.md). The upstream revisions used in the earlier full sweeps were not pinned. Keep a record of the source and weight revisions used for any new run.

## Prepare the raw computing environment

Use Linux with Bash, a C++17 compiler, CUDA and two Python environments as described in [the runtime table](../recorded/EXECUTION.md#runtime-environments-used). Set PY1 for R1 fitting and PY2 for the other stages. The [raw instructions](../REPRODUCTION.md#run-the-raw-pipeline) explain how to train the R1 encoders from the original series. The driver checks the 530 input files against their recorded hashes.

The lightweight offline check uses [requirements-check.txt](../requirements-check.txt). The environment files from the original experiments serve the separate workloads documented inside the embedded input.

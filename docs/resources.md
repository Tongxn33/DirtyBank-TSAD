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

The historical PaAno commit and Chronos-2 weight revision are not pinned in this snapshot. Record the exact revisions used in a new experiment. The dataset digests and archived scores allow separate checks of data identity and reported aggregates.

## Check the local data

Run this optional check from a writable copy with the saved results and the main Python environment. Set `TSBAD_DATA_DIR` first. It reads all 530 evaluation files, verifies the file digests and channel counts, then rebuilds the ordered header signatures and controls. The output should agree with [headers.csv](../results/v6/controls/headers.csv). Preserve the original for comparison.

```bash
python src/v6_controls.py --raw
python src/v6_verify.py
```

## Prepare the raw computing environment

Use Linux, Bash, a CUDA GPU with bfloat16 support and CUDA-enabled PyTorch. The [requirements](../requirements.txt) cover the main Python 3.11 environment. For R2 install the additional Chronos packages specified in the [raw pipeline](../REPRODUCTION.md#run-the-raw-pipeline). Use `TSFM_PYTHON_BIN` for a separate environment. A Python 3.10 interpreter needs compatible scientific packages in place of the Python 3.11 pins.

The native V6 replay kernels require GNU `g++` with C++17 and OpenMP. The driver checks this before the expensive runs. Test the compiler separately with `python scripts/check_compiler.py`. If the temporary filesystem blocks loading shared libraries, point `TMPDIR` to an executable, writable directory. No compiler is needed for the offline checks.

Follow the [cache instructions](../REPRODUCTION.md#cache-behavior) and [full commands](../REPRODUCTION.md#run-the-raw-pipeline). The original measurements include GPU timings and approximate retrieval. Record hardware and library versions when comparing new measurements. See [provenance](../NOTICE.md) for data and software terms.

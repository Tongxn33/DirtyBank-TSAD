# Execution and provenance

## Original inputs

The bundled input file `recorded/inputs/DirtyBank-TSAD-V1.tar.gz` has SHA-256 `2b981daa1792908ccd17d1796e3d2e6b781df44f8bb95acf43ed4d91844fbaa6`. This checksum applies only to the embedded input file. Verify the complete download with the separate release manifest. Its `NOTICE.md` describes authorship, third-party terms and dataset access. The 530 evaluation file names, layout and digests are in `data/CLEAN_MANIFEST.json`. Each raw CSV must be identical at the byte level, including line endings. The label is the last column. Missing signal values use forward fill, backward fill and then zero. The full run checks the digests before using cached numeric inputs. For an independent execution use an empty working directory.

| Variable | Source | Input check |
| --- | --- | --- |
| `TSBAD_DATA_DIR` | [Univariate](https://www.thedatum.org/datasets/TSB-AD-U.zip) and [multivariate](https://www.thedatum.org/datasets/TSB-AD-M.zip) series | Parent of TSB-AD-U and TSB-AD-M, 530 matching CSVs |
| `TSBAD_UPSTREAM_DIR` | [TSB-AD source](https://github.com/TheDatumOrg/TSB-AD/tree/303dffb) | `TSB_AD/evaluation/basic_metrics.py`, SHA-256 `1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707` |
| `PAANO_SRC_DIR` | [PaAno source](https://github.com/jinnnju/PaAno) | `model.py` and `utils/utils.py`, SHA-256 recorded in each R1 staging record |
| `CHRONOS2_DIR` | [Chronos-2](https://huggingface.co/amazon/chronos-2) | `model.safetensors` and `config.json`, SHA-256 recorded in each R2 staging record |

## Runtime environments used

| Component | PY1, R1 fitting | PY2, embeddings, shared scoring and summaries |
| --- | --- | --- |
| Python | 3.11.17 | 3.10.12 |
| PyTorch runtime | 2.7.1+cu126 | 2.9.0+cu128 |
| NumPy | 2.3.2 | 2.2.6 |
| pandas | 2.3.1 | 2.3.3 |
| SciPy | 1.16.1 | 1.15.3 |
| scikit-learn | 1.7.1 | 1.7.2 |
| tqdm | 4.66.5 | 4.70.1 |
| Chronos, Transformers, Accelerate | unused | 2.3.2, 4.57.1, 1.15.0 |

Use CUDA builds appropriate to the driver. Check `torch.__version__` and `torch.cuda.is_available()` inside each interpreter. The run records reflect the loaded PyTorch library. The measurements used Linux and GeForce RTX 4090 GPUs with float32 matrix-multiplication TF32 disabled. The VUS-PR accelerator uses a C++17 compiler. `review_metrics.py test` checks test vectors and real scores against upstream code. `review_validate_gpu.py` compares the masked top-three shortcut with exhaustive retrieval, tests point aggregation and compares samples of stored Chronos-2 embeddings, ordinary forward passes and CUDA graphs. These checks do not establish equivalence for arbitrary hardware or series.

## R1 training and replay

The public raw workflow leaves `FIT_DIR` unset and fits 1,848 models from scratch. Each seed covers 403 chronological and 213 paired targets. The staging records include a digest for each fitted model and the runtime configuration. The release omits the fitted weights. Offline verification uses the logged measurements. It does not require a new fit.

Training seeds determine sampling and initial RNG state. CUDA training can lead to distinct weights across repeated fits. A new fit is frozen for all methods and arms in that file, seed and design. Compare within-run differences and inspect `A_V1_drift.csv` and `B_V1_drift.csv`. Do not assume bitwise identity with historical estimates.

`R1_audit_torch*.csv` describes two selected cases, 828 Exathlon U and 003 MSL M, seed 2027, clean and three ES histories. Reloading the current weights under the scoring environment reproduced all eight AP values. A fresh fit under the training environment changed some scores. This diagnostic cannot recover or authenticate weights from the previous study. `R3_audit_torch*.json` and `CS_pool_diagnostic.csv` compare numerical paths, waveform clipping and alternative peer eligibility on selected inputs. Those audits motivated an additional peer-pool sensitivity, recorded separately.

## Restart behavior and storage

Plan for at least 100 GiB of free scratch space plus space for original data, software and model files. Run a single `bash run.sh raw` in an independent directory using one CUDA device. The supplied commands serialize the stages for readability. Production used up to eight devices with several workers and per-record file locks. Optional high-throughput execution can share cache and measurement folders across GPU workers after data staging. Each worker selects a single exposed device. Do not re-run data preparation, aggregate results or extract archives concurrently in that directory.

A raw run writes a local log. Stage and score workers use a temporary file and atomic rename for completed records. A memory check can defer a target. If completion checks fail because some files were deferred, rerun with the same `WORK` on a less busy device. A fit ID links a score file to the saved checkpoint or embedding archive hash. Seeds 2027–2029 index training for R1 and the randomized injections for all tracks. R2 embeddings and deterministic A/R3 scoring use one stored state. B/R3 refits its channel scale per history and stores the parameters.

Successful measurements have unique identifiers. The executed export includes per-job coverage and a description of interruptions in `RUN_STATUS.md`. An interrupted worker can be replaced by a worker using the same output directory. No authoritative per-attempt log is available for the historical export. A manifest reconstructed from its seeds is never a contemporaneous execution record.

The bundle includes metric values, identifiers, configuration, event assignments, mask bytes and hashes. Large raw inputs, full point-score arrays and embedding matrices are regenerated by the raw pipeline. A hash of a serialized file can depend on the library and serialization method. Use file identities and stored hashes for the specified snapshot. Use numeric and protocol comparisons for a new execution.

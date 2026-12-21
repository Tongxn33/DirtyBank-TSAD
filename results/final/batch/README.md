> **V1 result mapping.** This document describes the archived inputs. See the [current results](../../../RESULTS.md) for the logged pairs, the chronological comparison and the M1 control.

# Which scores share a run?

Run `python src/final_batch.py` from the artifact root after `revision_a.py` and `revision_stride.py`. This CPU audit requires the saved results, NumPy and pandas. It neither fits a model nor changes a primary score. The tables describe the supplied scores. Re-running a model can change the results on individual files.

## Reading the outputs

* `provenance.csv` identifies the input batch and original column for each of the 14 methods on all six Protocol A tracks, separately for AP and VUS-PR. The program checks all file scores against that column before averaging. The archive uses the historical filename `table2_complete_*` for the joined data behind **Table 3**.
* `drift.csv` gives **base minus Stream 1** in percentage points (pp) for every overlapping method on the matched files. The mean is signed. The other summaries use absolute differences. The quartiles use linear interpolation. A maximum of zero gives the first file among tied maxima.
* `r2_scores.csv` preserves both inputs, their signed difference and the actual Table 3 score per file for Dirty, OrCB, 3a, both 3b variants and the selected traditional opponent. The two batches lack some methods. Empty entries denote unavailable measurements. The U-only AP column `replay16` comes from an additional run using dense query embeddings subsampled at stride 16.
* `contrasts.csv` reports file means of **lhs minus rhs** and source-paired marginal 95% percentile intervals. Each comparison uses the assembled table, then every available single export. For each split, the traditional opponent maximizes file-mean AP over the eight traditional methods in the assembled full cohort. We keep this choice for both metrics, for all batches and in the RD and ZD subsets. We draw as many sources as observed, with replacement, from the sorted source names in that subset (10,000 draws, NumPy default RNG seed 2027). Each selected source contributes all its files with multiplicity. The intervals describe uncertainty under source resampling and omit uncertainty in comparator selection. No additional hypothesis tests are attached to this sensitivity analysis.
* `wins`, `ties` and `losses` count files. `reversals` counts strict changes of sign against the assembled comparison. `tie_changes` records a switch into or out of a tie separately. The numerical tie tolerance of 0.000001 pp only guards against roundoff. All means and intervals use unrounded values. The audit independently reconstructs the 96 corresponding all-file contrasts and intervals in `results/revision/a_contrasts.csv`.

## Input selection and verification

Under `results/`, the base exports reside in `task1_r1_paano/`, `task1_r2_chronos2/` and `task3_r3_protoA/`. The filter and missing-method runs (Stream 1) reside in `phase2_experiments/stream1_protoA_gaps/`. The assembled table is in `phase2_experiments/pre_stage3_closure/`. The dense-query repeat is `revision/stride_A.csv`. The program verifies the common 265 U and 138 M filenames against the intersection of the base exports, joins to `data/CLEAN_MANIFEST.json`, checks source membership and verifies historical label counts where present.

The method-level merge follows `src/phase2_pre_stage3_closure.py::run_mine3_table2_and_cis`. It keeps paired std/IQR scores together and fills gaps in baseline coverage. One rule applies to every file in a track regardless of its AP. The original assembly and alternative differences are both preserved.

| Representation | Stream 1 columns in the primary table | Remaining primary columns |
| --- | --- | --- |
| R1 | Dirty, OrCB, 3a, 3b-std, 3b-IQR, Order-20, Event-3NN, Event-5th, weighted centroids | Base |
| R2 | 3b-std, 3b-IQR | Base |
| R3 | 3b-std, 3b-IQR, Event-3NN | Base |

The base column `p3b_B8_m3_mad25` maps to 3b-std in the supplied regeneration code. In `run_protoA_r1_r2_base.py::_score_bank_suite`, the mask feeding that column explicitly calls `compute_macro_3b_keep_mask` with `scale_mode="std"`, 8 blocks, the third external block, multiplier 2.5 and quantile floor 0.65. In `macro_defenses.py` this uses the maximum of 1.4826 MAD, 0.25 population SD and 1e-8. The R3 base implementation computes that rule inline. The primary table takes **both** variants from Stream 1 on all tracks, with explicit std and IQR settings. The old base column enters the sensitivity audit only.

For R2 the program checks all 403 Stream 1 JSON files against the corresponding summary records including the historical dirty-window fraction, labels, identity, AP and VUS-PR. It checks base history and query lengths and channel counts against the manifest and compares exposure counts against the R3 base export on the same files. Both R2 generators import the same data loader and encoding routine. They use the split at `tr + floor((T−tr)/2)`, with history beginning at `tr` and the suffix beginning at that split. The loader uses float64 signals, forward fill then backward fill and zero fill for remaining missing values. For H historical points, both use integer `linspace(0, H−96, min(2048, H−95))` reference starts. Queries start at 0 every 16 points with the last legal start appended if omitted. `n_refs` and `n_queries` reconstruct these counts from lengths.

The base generator encodes the union of ordinary and oracle reference starts, then gathers each bank separately. Stream 1 encodes the two banks in separate calls. The distance paths and query chunk sizes also differ (2,048 versus 4,096). Cached scores and common metadata cannot distinguish effects of batching, floating-point arithmetic or implementation history. The regenerated starts describe the supplied generators. The archived base CSVs contain neither per-window runtime tensors nor a complete record of the historical jobs, software versions and retries. A base export can combine earlier runs, especially for R1, as documented by `task1_clean_r1_r2.py`. The code establishes the current regeneration path. Identical hardware operations in every earlier run cannot be verified from these exports.

## Effect of keeping comparisons within a batch

The following entries use the archived file-weighted AP in pp. Each cell reports U / M. The R2 traditional opponent is Event-5th on U and Order-20 on M. A dash indicates missing coverage.

| R2 contrast | Table 3 | Base export | Stream 1 | Dense repeat at stride 16, U only |
| --- | ---: | ---: | ---: | ---: |
| 3b-std − Dirty | +2.156 / +9.099 | +2.125 / +9.084 | +2.046 / +9.085 | +2.122 |
| 3b-IQR − Dirty | +2.015 / +6.459 | — | +1.906 / +6.445 | — |
| 3a − 3b-std | +1.865 / +1.569 | +1.896 / +1.584 | +1.857 / +1.593 | +1.844 |
| 3a − selected traditional | +2.930 / +5.058 | +2.930 / +5.058 | — | +2.936 |
| 3b-std − selected traditional | +1.064 / +3.489 | +1.034 / +3.474 | — | +1.092 |

For R2 Dirty, mean drift is −0.109 / −0.014 pp and median absolute drift is 0.0024 / 0.0082 pp. The maximum absolute changes are 31.25 / 1.31 pp. On `499_UCR_id_197_Environment_tr_2046_1st_5703.csv`, Dirty and 3b-std both score 50.83 in the base export and 82.08 in Stream 1. The mixed comparison assigns a 31.25 pp advantage to 3b-std on this file. Within Stream 1 the sign of the 3b-std advantage strictly reverses on 3 U and 6 M files relative to the mixed comparison. A further 18 U and 17 M files switch into or out of ties. On ZD, its mean difference changes from −0.78 / −0.45 to −1.04 / −0.51 pp. The full-cohort point estimates retain their direction. Both full-cohort Stream 1 intervals for 3b-std minus Dirty include zero. For full-cohort Protocol A at stride 16, neither R2 batch contains both 3b-IQR and the selected traditional opponent.

Other tracks also show local sensitivity. The R1 Event-3NN base AP is lower on average than Stream 1 by 1.13 / 0.56 pp. Table 3 uses Stream 1 for both R1 event methods and the filters. The R1-M AP differences against Order-10 for 3a / 3b-std change from +2.16 / +1.58 to +2.12 / +1.51 when calculated within the base export. On the R1-M RD subset, the 3a minus Order-10 VUS-PR difference changes from +0.51 to −0.16 pp. Both marginal intervals include zero. The R3 3b-std AP agrees file by file between the exports.

## Implementation map

All scripts below are under `src/`. The kernels in this table describe the nearest-neighbor scores. Centroid scoring has a separate implementation. Reference storage uses chronological order. The window width is 96. Only R2 uses sparse queries in the primary experiments. All nearest-neighbor distance inputs use float32.

| Experiment | R1 PaAno | R2 Chronos-2 | R3 raw windows |
| --- | --- | --- | --- |
| Table 2(a), matched suffix at 20% | One clean-prefix fit per file and seed. Reuse that model, suffix embeddings and clean reference bank across donor pools and placements. Encode each injected bank. Chord. | Frozen. Encode suffix and clean bank once per target. Replace affected reference embeddings. Euclidean, automatic GEMM. | Refit HB per injected history for bank and suffix, cap standardized values at ±10⁶. Euclidean, automatic GEMM. |
| Table 2(b), full CS before alternative weightings | Compare contaminated versus clean training with the original bank. Chord. | Frozen. Chord. | — |
| Table 3, observed history | Fit on observed history in each run, average seeds 2027–2029. Chord. | Frozen. Base generator uses Euclidean with automatic GEMM. Stream 1 uses chord. | Fit HB on observed history, uncapped. Direct Euclidean. |
| Table 5, ES and CS sweeps | One clean-prefix fit per file, protocol and seed per run. Reuse it across rates and placements. Chord. | Frozen, reuse clean embeddings at unaffected starts. Chord. | Refit HB on the injected history and use it for both banks and the suffix. Uncapped. Direct Euclidean. |
| Panel 1, common suffix | — | — | Freeze clean HB. Uncapped. Direct Euclidean. |
| Panel 2, fixed snippets | One clean-prefix fit per file and seed for all placements. Chord. | — | Freeze clean HB. Uncapped. Direct Euclidean. |
| Panel 3, ES at 20% | Fit on contaminated history for each file, placement and seed. All methods share this fit within that repeat. Chord. | — | — |

* **R1.** `task2_b2_paano_complete.py::train_paano_native` uses RevIN, 100 AdamW steps, batches of at most 512, cosine learning-rate decay from 1e−4 toward 1e−5 and the best training loss. `encode_windows` yields 64 normalized coordinates. Separate executions with the same seeds can produce different fits.
* **R2.** `phase2_stream1_protoA_gaps_and_iqr.py::encode_chronos2_windows` uses frozen bfloat16 model weights and independent channel contexts with no external scaler. For each channel, pool the first six tokens by their float32 mean, replace nonfinite values by zero, L2 normalize, divide by √C and concatenate to 768C coordinates. The code stores embeddings as float16 and converts to float32 for distances. Chord computes √max(0, 2−2xᵀy). Euclidean with automatic GEMM uses `torch.cdist` with `use_mm_for_euclid_dist_if_necessary`. The two formulas agree for exactly unit vectors in exact arithmetic. Rounding can change vector norms, distances and ranks. `revision_stride.py` supplies the independent U-only repeat with the Euclidean kernel.
* **R3.** `task3_r3_protoA_and_scalers.py::fit_scaler` centers each channel on its median v. HB uses the largest of 1.4826 MAD, IQR/1.349 and 0.001(1+|v|) as divisor. `flatten_windows_at` divides by √(96C). Direct Euclidean uses `donot_use_mm_for_euclid_dist`. The separate capped scaler experiments have their own configuration.
* **Donor clipping.** In CS, first standardize the donor snippet using its donor-prefix HB fit, clip at ±50 and map to the target prefix scale. This injection step applies across representations, independently of the ±10⁶ cap on R3 distance inputs in Table 2(a). The full CS sweep excludes repeated target digests after scoring. Table 2(a) also deduplicates the eligible donor files and excludes a target's own digest.

### Comparators and information use

* `stage4_exp_A1_leakage_isolation.py::score_and_hit_rate` runs Dirty and the three filters on matched suffixes. No traditional winner is selected here. Use the shared Clean_0 and dirty and filtered scores for these contrasts. The auxiliary R3 oracle in those raw jobs resamples surviving starts or falls back to Dirty when fewer than five remain. It is excluded from those contrasts.
* `run_protoA_r1_r2_base.py`, `task3_r3_protoA_and_scalers.py` and `phase2_stream1_protoA_gaps_and_iqr.py` supply Table 3. The eight traditional candidates are Order-10, Order-20, Event-3NN, Event-5th, SelfTrim, B2, weighted centroids and SoftPatch-LOF. Dirty, the filters, known-count retrieval and OrCB do not compete for the traditional slot. Known-count retrieval uses historical anomaly counts. Protocol A OrCB uses historical labels and can change reference starts. Ordinary methods receive no labels.
* `run_leakfree_protoB.py` and `phase2_stream2_r2_chronos2_protoB.py` supply the ordinary rate sweep. Those scoring paths record Event-5th only among the two event queries, leaving seven common traditional methods. Their coverage limits winner statements to this set. `revision_b.py::pair_cells` keeps 3b-IQR minus Dirty and std minus IQR within the paired 20% repeat for R1 and R3 (`stage4_exp_A3_anchors_and_iqr.py`). The displayed primary std minus Dirty comes from the original sweep. R2 scores both variants together. Sweep OrCB restores the pre-injection values at the original starts.
* `revision_mechanisms.py::compare` calculates the query and placement diagnostics. Panel 2 measures support over eight blocks by testing whether an injected reference lies strictly closer than the third neighbor from the whole pristine bank at identical starts. Macro-3a independently takes the fourth smallest of ten block minima. `revision_dirty.py` adds Event-3NN and IQR in the separate DirtyEnc experiment, providing the full set of eight traditional comparators.

# Measurements and checks

Paths below are relative to `results/revision2/`. Protocol, eligibility, sign conventions and the two peer-pool definitions are in [PROTOCOL.md](PROTOCOL.md). The offline driver recomputes summaries in a separate directory and checks them against these files.

Start with `A_overview.csv` for all fixed and reselected intervals. `B_overview.csv` and `singleton_first/B_overview.csv` give all 18 matched comparisons, changes from 5% to 20%, restricted-peer effects, deviations from the archive and matched-control results with marginal intervals.

## Chronological splits

| Location | Contents and use |
| --- | --- |
| `A_boundaries.csv` | For each of the 403 splits, adjacent labels at the cut, digest, history and suffix counts. A continuous labeled run crosses when both adjacent labels are one. |
| `staging/` | 1,848 R1 fitted model records and 616 frozen R2 embedding records across A and B. Each holds a SHA-256 and runtime settings. |
| `A_runs/` and `A_metrics/` | 2,015 matching pairs of records. Join by file stem. Each execution scores 14 methods from the same inputs. The metric JSONs use the 0–1 scale. |
| `A_seeds.csv`, `A_files.csv` | Per-fit AP and VUS-PR on the 0–100 scale, then seed means. Verify 403 files per representation, three R1 fits and one R2 and R3 run each. |
| `A_means.csv`, `A_fixed.csv` | Table 3. Select `subset=all, weight=file, selection=file, metric=AP` in the second file to recover 18 paired differences, source counts, marginal intervals and corrected tests. Use `VUS_PR` for its separate family. The AP column of Table 7 uses the same `A_means.csv` with `weight=file`, `metric=AP` and tracks R1-U and R3-M. The timing measurements come from the original benchmark. |
| `A_reselection.csv`, `A_probabilities.csv` | For each bootstrap draw select the best traditional opponent by AP for the indicated weighting. Selection frequencies are provided on the full cohort. |
| `A_subsets.csv` | Rebuilding vs Dirty, skip oracle and ZD effects. `no_cross` drops 13 U and 15 M files before averaging. `RD_equal_no_cross` also requires a dirty history and equal bank sizes. Equal size alone does not preserve temporal coverage. |
| `A_V1_drift.csv`, `A_V1_agreement.csv` | Diagnostics against the historical base export for shared methods and metrics. No historical AP or VUS-PR enters the new Table 3. |

## Paired donor experiments

| Location | Contents and use |
| --- | --- |
| `B_inference.csv`, `B_filter_effects.csv`, `B_filter_counts.csv` | Table 2(a) and Section 5.1. Earlier paired scores and both inference procedures. The per-file vs per-source comparison averages seed means. |
| `B_query_coverage.csv` | Additional Panel 1 analysis. Contrast of ES minus CS normalized score drops in fully vs partially anomalous queries from the same file. |
| `B_targets.csv`, `B_alternate_pools.csv` | Cut positions, lengths, candidate event counts, affected files and fallback status for singleton first. |
| `B_manifest/*.json.gz` | 213 primary manifests, each with three seeds, three placements and four nominal rates. Each row stores slot and donor streams, actual event and slot bounds, offsets, reflection, amplitude, and point, window and sampled reference exposure. |
| `B_runs/*.json.gz` | 1,917 primary execution records. Each contains clean, 12 ES/CS and three restricted CS cells. Each unrestricted cell saves 12 AP values in the order given by `fields`. Each restricted row uses Dirty only. If the strict pool changes no draws, the previously computed CS score is reused after a hash check. |
| `B_singleton_manifest/`, `B_singleton_runs/` | Ten alternative manifests and 90 additional execution records. For keys in this directory read the alternative manifest with the same name. |
| `B_peer_draws.csv`, `B_peer_reconstructions.csv` | Both executed peer rules at 20%, with per-slot overlap flags and per-history reuse. `B_reconstructed_slots.csv` combines original ES and naive reconstructions with the alternative peer pool. This last file is an inferred historical trace. |
| `strict_pool_U.csv`, `strict_pool_M.csv` | Suffix-disjoint event lists before applying target-specific matching and eligibility. The executed restricted arm is `DS`. |
| `B_exposure.csv`, `B_exposure_seeds.csv` | Realized exposure across all four nonzero rates on the matched design. Exposure is identical across donor rules. The optional redraw count refers to the digest-representative rule only. |
| `B_reconstructed_clipping.csv`, `B_reconstructed_subsets.csv` | Reconstruction sensitivities on earlier scores. Reflected in both arms requires reflection in every seed. The no-reflection subset requires zero reflected slots in every seed in both arms. |
| `B_seeds.csv`, `B_targets_scored.csv` | Per-cell AP and bank sizes, then 0–100 effects by file on the paired comparison. Masks are packed with NumPy big-endian bit ordering. Ignore padding beyond the number of sampled starts. |
| `B_paired.csv`, `B_tests.csv`, `B_rate_and_archive.csv` | CS minus ES, filtered gap, reduction, restricted CS minus ES, restricted minus ordinary CS, rate changes and deviation from the historical paired contrasts. |
| `B_stratified.csv`, `B_paired_low.csv` | Bins use each file's mean exposure over seeds. `under50at5` selects at 5% and carries the same files to 20%. `under50both` enforces the limit at both rates. These subsets change the tested population. |
| `B_controls.csv`, `B_control_tests.csv` | Keep rates, clean-history costs, net changes vs Dirty, 3b-std minus retention-matched controls, source intervals and per-family Holm tests. A positive `std_block` measures an advantage over random selection at equal within-block counts. |
| `B_V1_drift.csv`, `B_V1_agreement.csv`, `B_peer_rule_agreement.csv` | Paired 20% checks against historical AP. The last file isolates the ten changed files under both rules. |
| `singleton_first/` | Full parallel set of rate, restriction, control, agreement and inference summaries with the alternative peer rule. The same recipient never enters twice. |

## Raw-window sensitivity

`R3_factor_runs/` stores matched scores for 639 recipient–seed combinations. `R3_factor_seeds.csv` contains 3,834 arm-level histories. `R3_factor_files.csv` averages seeds before resampling. `R3_factor_effects.csv` reports exposure to the numeric cap and paired contrasts. In a CS minus ES gap, `scale_mm` is refitted minus fixed HB at capped GEMM, `kernel_fixed` is GEMM minus direct at fixed capped HB, and `cap_fixed_direct` is capped minus uncapped at fixed direct HB. `interaction` compares the two scaling effects. An untriggered cap is exactly the same input. For a history with an affected input we score the uncapped version as well.

## Original items and data access

Extract `inputs/DirtyBank-TSAD-V1.tar.gz` to inspect earlier CSVs, run code and figure sources. Its `README.md` indexes the full sweeps, query diagnostics, encoder factorial, approximate retrieval, timing and scaling workloads. Consult its `REPRODUCTION.md` for legacy commands. Those checks use the historical snapshot. The current paper's revised comparisons and primary A table use the measurements indexed here.

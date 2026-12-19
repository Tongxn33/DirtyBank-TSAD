# Reading the cohort sensitivity results

Run `python src/evidence_cohorts.py` after `src/revision_a.py`. The script uses the archived file-level scores and the SHA-256 manifest. It needs neither model weights nor raw observations. The values in the CSV files are on the 0–100 scale. A difference is measured in percentage points.

## Historical window availability in Protocol A

`short_files.csv` covers all 270 U and 144 M files with two evaluation classes. The `matched` flag selects the same 265 U and 138 M files as Table 3. All 14 methods have finite AP and VUS-PR on those files in all three representations. The check concerns completed file-level results. It does not count execution retries.

For history length L and window length W = 96 there are N = L − W + 1 starts. The bank has R = min(2048, N) starts from the integer grid `np.linspace(0, N-1, R, dtype=np.int64)`. The minimum R in the matched cohort is 155 on U and 203 on M. Each record joins the history statistics in `results/task3_r3_protoA/*_per_file.csv` with `data/CLEAN_MANIFEST.json`. The script recovers the number of eligible clean windows from the recorded fraction of contaminated starts and checks that the result is integral. It also checks the split length and source of every file.

| Operator | Treatment of limited candidates |
|---|---|
| OrCB | Sample up to 2,048 clean windows from **all** clean starts. The 5 U and 6 M histories with no clean window are excluded from Table 3. The smallest matched clean counts are 30 U and 8 M. No matched file requires fewer than three neighbors. Table 9 has a separate all-file population. |
| SoftPatch-LOF | For each start count all other sampled starts at least W apart from it. If the minimum over the bank is below 20, remove only the diagonal across the whole bank. Otherwise exclude all overlaps. In either case use 20 neighbors. The code switches modes before inspecting any query label. |
| B1 Event-3NN, Event-5th and SelfTrim | Pick the nearest remaining reference and remove all starts within a strict distance of 2W. If candidates run out, reuse the last finite distance. SelfTrim applies this rule to the reference-to-reference calculation before removing the upper tail. |
| Dirty, Order-k and B2 | Every bank supports a three-distance mean at ranks 1 and at the rounded 5%, 10% and 20% starting ranks. B2 aggregates the four resulting ranks. For the label-assisted rank diagnostic the last rank is capped at R. The flag `known_rank_capped` records whether the contaminated count plus three exceeds R. |
| 3a, 3b, SelfTrim and LOF pruning | All 10 or 8 blocks are nonempty. The 65th-percentile floor for 3b and 90th-percentile thresholds for the two other filters retain at least five references at the observed bank sizes. The implementation would keep the entire bank if fewer than five survived. |
| Weighted-kMeans | Request min(20, max(2, floor(R/16))) centers. A nearly constant bank or one with fewer than eight inputs returns zero scores. A single occupied cluster gives ordinary distance to its center. Bank size alone never triggers the small-input case here. |

`min_nonoverlap` is the smallest LOF candidate count over the bank. `refs_below_20` is the number of references with a shortfall. For an unsampled grid of N starts each reference excludes at most 2W − 1 starts including itself. The minimum number available is max(0, N − 2W + 1). The first length that guarantees 20 is L = 306. The exact sampled-start check also covers longer histories. Eight U files and one M file use the fallback. The rule depends on timestamps alone and therefore applies identically across R1, R2 and R3 and across seeds. This is a reconstruction of candidate availability from the implementation, not a log of hardware executions.

`b1_3_impossible` and `b1_5_impossible` indicate that even the full start grid lacks enough events spaced at least 2W apart. The `guaranteed` flags use a sufficient bound. Each selection masks at most 4W − 1 starts, so R > (k − 1)(4W − 1) suffices for k selections in any order. Between these bounds, exhaustion depends on the query and its representation. The R3 query-level measurements are in `results/stage4_closure/stage13_scientific_enhancements.json`, under `task3_b1_shortage.capacity_by_split`. R1 and R2 have no comparable per-query logs here.

## Comparing the six tracks

`short_means.csv` lists all 14 methods for each track and cohort. The `all` cohort is Table 3. The `nonoverlap` cohort drops the same 9 files from every method and keeps 257 U and 137 M files. The traditional comparator is the AP maximizer over the eight traditional candidates, selected anew on each track and cohort. Its identity remains fixed for both metrics and for the source draws.

`short_contrasts.csv` gives each block method minus that comparator. It follows the resampling procedure in `src/revision_a.py` with 10,000 whole-source draws and seed 2027. Percentile intervals are marginal. The two-sided tail area doubles the smaller of the two proportions at or across zero, adding one to each numerator and denominator and capping the result at one. Holm adjustment is separate for each metric and cohort. The `holm6` family spans six tracks for one block method. The `holm18` family spans all three block methods across six tracks. Both use unrounded tail areas. The full-cohort estimates are checked against `results/revision/a_contrasts.csv`. These comparisons condition on comparator choice. Reselection within each draw is reported separately in the latter file.

## CrossSeries target weighting in Table 2(b)

`duplicates_files.csv` contains one row per original multivariate CS target, track, morphology and metric, averaged over seeds 2027–2029. All contrasts use 20% nominal injection and the full evaluation suffix. The common-suffix experiment in Table 2(a) uses a different population. No score, donor pool or injection changes across the following aggregations.

- R1-M uses `results/leakfree_protoB_cross_series/r1_paano/M_Eva_encoder_immunity_r20_allseeds.csv`. The value and reference are DirtyEnc and CleanEnc on the restored clean bank, respectively.
- R2-M uses `results/phase2_experiments/stream2_r2_protoB/cross_series_M_Eva_all_cells.csv`. The value and reference are Macro-3a and Dirty on the same contaminated bank.
- The reported effect is value minus reference. `VUS` denotes VUS-PR.

`duplicates_summary.csv` compares equal file weights (150 files), equal digest weights (mean within each SHA-256 group, then mean over 135 groups), and singleton digests only (131 files). The last population is cross-checked against the stored CS target list. Four repeated digests account for 19 files. Moving from file to digest weights changes representation of these groups. Removing them altogether changes target eligibility as well. The contrasts quantify sensitivity to aggregation and population choice.

# Exposure and saturation in Protocol B

Run `python -B src/final_exposure.py` from the artifact root. The script reads the manifest, cached runs and paired evidence tables. It writes the five CSVs here. No signal files, encoders or accelerator are needed. The sweep and common-suffix designs have separate injection schedules and different target sets. Use the corresponding run records for each.

## Rate sweeps

[sweep_runs.csv](sweep_runs.csv) has one row per protocol, target file, seed and injection condition. For each of the 2,064 protocol–file–seed combinations there is one clean history and 12 injected histories (three placements at four rates). EventSplit (ES) includes 154 U and 113 M targets. CrossSeries (CS) uses the 290 U and 131 M targets in the [CrossDedup lists](../../phase2_experiments/pre_stage3_closure/dedup_cross_series_cohorts.json).

The three percentages measure different events.

| Field | Numerator | Denominator |
| --- | --- | --- |
| `point_pct` | Points in the injected mask | Prefix length H |
| `win_pct` | Length-96 windows intersecting that mask | All H − 95 starts |
| `bank_pct` | Sampled references intersecting that mask | R = min(2,048, H − 95) |

Reference starts are `np.linspace(0, H-96, R, dtype=np.int64)`. A fully saturated bank (`full=1`) means every sampled window contains at least one injected point. Individual windows can still contain many clean points. The script checks agreement of R1 and R3 exposure records in the two `leakfree_protoB_*` trees. R2 uses the same injector, seed schedule and reference positions. Its run records (`results/phase2_experiments/stream2_r2_protoB/runs/` in the complete archive) store only the all-window rate, which the script verifies against R1 and R3. See [the R1/R3 runner](../../../src/run_leakfree_protoB.py) and [the R2 runner](../../../src/phase2_stream2_r2_chronos2_protoB.py).

[sweep_distribution.csv](sweep_distribution.csv) reports the minimum, quartiles, median, maximum, interquartile range (Q3 − Q1), and frequency of full saturation at each nominal percentage. Quantiles use linear interpolation. Each protocol–file–seed combination has equal weight. The clean row is repeated for display under each placement. Histories shorter than 960 points (10 window lengths) form the short group. The long group includes 960. The pooled rows combine both protocols and both splits. A target may appear in both protocols. These are descriptive workload frequencies, with each history counted once across representations.

## Common suffix at nominal 20%

[locked_targets.csv](locked_targets.csv) lists all 213 targets and the M3 saturation indicator for each seed. The three donor pools share positions, so the file-level rule uses one record per target and seed after checking their agreement in [the trace](../../evidence/injection_cells.csv). Only M3 reaches full saturation. Of 639 M3 target–seed pairs, 116 saturate, including all 87 short histories and 29 of 552 long histories.

One full bank in any of the three M3 seeds excludes the entire target from all 18 comparisons. The same 101 U and 71 M targets remain for every placement, with all three seeds retained. [locked_sources.csv](locked_sources.csv) shows the change in source composition. U falls from 15 to 12 sources and M retains all 10. This analysis changes the population of scored targets while leaving the original draws, donor pools and fitted models intact. It cannot isolate an effect of saturation from history length or source composition.

The `aux_fallback_seeds` column counts M3 seeds with fewer than five unaffected windows among **all** candidate starts. The [auxiliary R3 oracle](../../../INJECTION_PROTOCOL.md) falls back to Dirty in these cases (123 target–seed pairs in 43 targets). The AP analysis uses no oracle score and excludes only the 41 targets with full sampled-bank saturation.

[locked_ap.csv](locked_ap.csv) compares `all` with `never_full`. Within each representation, split and placement, pair Dirty AP scores from [the common-suffix grid](../../stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv) by file and seed. Average CS minus ES over seeds within each file and then equally over files. Values are AP percentage points. The marginal 95% percentile intervals use [the same estimator](../../../src/evidence_contrasts.py) as the main comparison. Each of 10,000 draws (seed 2027) samples the original number of sources with replacement and includes all retained files from each selected source. The script checks unfiltered cohort means and limits against [paired.csv](../../evidence/paired.csv). Intervals on the restricted cohort describe sensitivity to target selection.

# Fixed-scale scores, crossings and sampling precision

Run `python src/final_diagnostics.py` from the artifact root after the evidence summaries. This step reads the saved measurements, with no re-encoding. Score differences are in percentage points (pp).

## Same files as Panel 1

[query_files.csv](query_files.csv) uses the eligibility flags in [queries_cohort.csv](../../evidence/queries_cohort.csv). We require both anomaly-overlapping and fully normal queries, which removes three U files. The results therefore use 126 U files from 14 sources and 84 M files from 10 sources. Each file contributes one row per placement. The input query replays (`results/revision/mech_queries/` in the complete archive) use raw windows, a frozen clean HB fit, identical reference starts and evaluation suffixes, and direct distances. The stored `dirty_ap` measures pointwise AP after averaging overlapping window scores. It is already on the 0–100 scale. We compare CS and ES on the same file and seed and then average the three seed differences within each file.

[query_ap.csv](query_ap.csv) gives means and paired marginal 95% percentile intervals. Each of 10,000 draws resamples the original number of whole source groups with replacement (sorted by source, NumPy seed 2027). Files retain equal weight within the draw. AP uses CS minus ES. The query columns copied from [queries.csv](../../evidence/queries.csv) use ES minus CS for the bounded drop on anomalous windows, the drop on normal windows and their difference. A positive result in each direction is consistent with greater suppression of anomalous scores and worse ranking under ES. These aggregate summaries do not identify mediation.

## Table 5 curves

[crossings.csv](crossings.csv) uses [b_table5.csv](../../revision/b_table5.csv). Each row is a curve of filter minus Dirty AP for one protocol, representation, split, placement, method and weighting. Read the 72 rows with `weighting=file` for the paper. The other 72 use digest weights.

- `nonmonotone` indicates that consecutive differences include both an increase and a decrease. This occurs on 43 of 72 file-weighted curves.
- `first_nonnegative` is the first observed rate with gain ≥ 0. The interpolated first crossing is zero for a nonnegative start. Otherwise we use linear interpolation from the previous observation. Missing crossings mean no such point through 20%.
- `negative_again` flags a later strictly negative observation. Of 49 curves ever reaching nonnegative gain, eight turn negative again (five 3a, three 3b-std). Four of these eight start below zero. This includes temporary losses even if the curve later returns to a gain.
- `sustained_nonnegative` and `sustained_positive` identify the first observed rate for which all observations from then through 20% satisfy ≥ 0 and > 0 respectively. The last rate alone can qualify. Neither implies performance between grid points or beyond 20%.

## Table 3 precision check

[digest_tails.csv](digest_tails.csv) reproduces the 18 AP contrasts for equal digest weights and a comparator chosen once by digest-weighted AP within each track. We average files within each SHA-256 digest, then give digests equal weight. The set of eight traditional candidates is in the [configuration map](../batch/README.md). We resample whole sources 10,000 times and extend the same stream to 1,000,000 draws. Both runs use the inclusive tails, correction for finite draw count and Holm family described in the [paired analysis](../paired/README.md). R3-M 3b-std versus B1-5th has 123 digests from 17 sources. At 10,000 draws its adjusted tail area is 0.050395 and at one million it is 0.046440. This evaluates Monte Carlo variation for a fixed resampling model. The starred comparison in Table 3 uses files as the averaging unit.


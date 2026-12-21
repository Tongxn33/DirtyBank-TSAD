> **V1 result mapping.** This document describes the archived inputs. See the [current results](../../../RESULTS.md) for the logged pairs, the chronological comparison and the M1 control.

# Protocol A comparisons in Table 3

Run `OPENBLAS_NUM_THREADS=1 python -B src/v6_batch.py` from the artifact root with NumPy and pandas. The script reads archived per-file scores and checks each full-cohort pair against the [batch audit](../../final/batch/README.md). Run `python -B src/final_batch.py` first if regenerating that audit. This analysis requires no GPU, fitted models or raw observations.

## Which results to use

Table 3 describes 265 univariate and 138 multivariate files. Read the method means and equal-source AP summaries as descriptive. Their column provenance is in [provenance.csv](../../final/batch/provenance.csv). For filter differences, uncertainty and tests, use the following files in this directory. Earlier comparisons in `results/revision`, `results/evidence` and `results/final` that subtract methods from different scoring runs are retained for diagnosing the merge.

- [contrasts.csv](contrasts.csv) gives differences against the fixed traditional comparator. Select `cohort=all, weighting=file, selection=file, metric=AP` for the main table. Select `VUS` for VUS-PR. `nonoverlap` drops histories shorter than 306 points, where LOF needs its overlap fallback. `long` keeps histories of at least 1,628 points. Each file-weighted subset selects the comparator by its own file means.
- [dirty.csv](dirty.csv) gives within-export filter gains over Dirty on all files, on histories with labeled faults (RD) and on histories without labeled faults (ZD). Select `metric=AP, subset=ZD` for the last row. No hypothesis tests are attached to these gains.
- [digest_tails.csv](digest_tails.csv) checks Monte Carlo variability for the digest-weighted AP contrasts with digest-based selection. The first 10,000 draws are a prefix of the million-draw run. For R3-M 3b-std against Event-5th, the adjusted values are 0.0504 and 0.0464. The repeated draws address numerical resolution, leaving the sources unchanged.

## Pairing rule

We identify the traditional method with the highest file-mean AP among the eight candidates in the descriptive table. We then hold its identity fixed for both metrics. Selection is conditional on this set of exported scores. Differences use only records containing both members of the pair in the same scoring export. We take the comparator's original export if available and the other export if it supplies both columns. For comparisons to Dirty we first try the filter's original export. Each choice applies to the entire cohort. No file changes exports in response to performance.

| Track | Fixed comparator | 3a | 3b-std | 3b-IQR | Traditional candidates in that export |
| --- | --- | --- | --- | --- | --- |
| R1-U | Event-5th | Stream 1 | Stream 1 | Stream 1 | 4 |
| R1-M | Order-10 | Base, pathA | Base, pathA | — | 1 |
| R2-U | Event-5th | Base | Base | — | 8 |
| R2-M | Order-20 | Base | Base | — | 8 |
| R3-U | Event-3NN | — | Stream 1 | Stream 1 | 1 |
| R3-M | Event-5th | Base | Base | — | 7 |

A dash denotes insufficient joint coverage. The corresponding numerical fields are empty. There are no direct estimates of the two R3 3b-IQR gains over Dirty either. Equal scores of another filter across exports do not fill missing pairs.

R1 Base joins multiple legacy experiments. Only columns from the same `pathA` input listed by `src/task1_clean_r1_r2.py` enter the R1-M contrasts. The Base column `p3b_B8_m3_mad25` maps to 3b-std under the supplied scoring code, as detailed in the batch audit. R2 Base uses Euclidean norm expansion and R2 Stream 1 uses chord distances. A single export is the most specific common record available for these comparisons. Historical per-window embeddings, exact execution states and complete retry histories are unavailable, so the analysis cannot isolate arithmetic from batch or fit changes. Table 2(a) comes from a separate matched experiment.

## Statistical interpretation

Effects are in percentage points. The script averages three PaAno seeds within file using the supplied per-file summaries. For `weighting=digest`, files are first averaged within whole-file SHA-256 groups. With `selection=file` the original comparator is held fixed. With `selection=digest` the method with highest digest-mean AP is selected before resampling. Source counts, counts with a strictly positive difference and leave-one-source-out ranges use that same fixed comparator.

For each metric and analysis we keep the original 18 slots, one per filter and track. We feed a value of one into Holm's procedure for each missing pair and leave that pair's estimate, interval and test fields blank. Thus 13 contrasts are estimable per metric in the primary analysis. The exploratory `holm6` column applies the same convention separately by filter. It does not define the table stars. Source draws use NumPy's default generator, seed 2027, and 10,000 samples of whole sources with replacement from sorted source labels. Each sampled source contributes all its units with multiplicity. Intervals use marginal 2.5th and 97.5th percentiles. The two-sided bootstrap value is twice the smaller tail proportion at zero, adding one to the count and denominator and capping at one. The source bootstrap requires independent, exchangeable sources.

The re-selection diagnostic chooses the highest mean AP on each draw among traditional candidates **in the same export** and scores that choice on the requested metric. The CSV names each candidate and leaves the diagnostic blank when only one is available. For the three primary AP contrasts passing Holm, the candidate counts are eight, eight and seven. The seven in R3-M omit Event-3NN. All three diagnostic intervals include zero. This sensitivity analysis gives no selection-adjusted significance guarantee.

## How much did pairing change the estimates?

The [per-export audit](../../final/batch/contrasts.csv) uses `batch=table` for the descriptive merge before pairing. In R1-M, 3a minus Order-10 shifts from 2.16 to 2.12 AP points, and from 2.91 to 2.44 VUS-PR points. The signs change on one and ten files, respectively. On R2, pairing 3b-std with the selected comparator in Base gives 1.03 and 3.47 AP points on U and M. Pairing it with Dirty in Stream 1 gives 2.05 and 9.08. Because the two questions use different exports, subtracting two descriptive scores can give a different value. The gaps for the 13 estimable primary comparisons have the same signs and Holm decisions after dropping the nine histories where LOF used its overlap fallback, for both metrics.

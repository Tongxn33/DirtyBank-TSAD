# V1 validation

| Check | Expected result |
| --- | --- |
| `python3 -I -S scripts/check_paired.py` | 129 univariate and 84 multivariate targets, 3 seeds per pair, 18 comparisons at each of 5% and 20%, and 6 M1 estimates |
| `bash run.sh verify` in the named archive | 47 regenerated CSVs and 22 paired and M1 outputs |
| `bash run.sh figure` with local fonts | NEK 283 illustration and the current 18 file-weighted gaps with marginal intervals |
| R1 provenance | 616 fit records per seed, 403 chronological and 213 paired. The records contain model identifiers and hashes. |

## Interpreting a match

The quick check uses saved AP values, computes CS minus ES within each seed, and then averages within each file. It verifies file and source means and the extrema over single-source exclusions. The 20% Dirty gaps span 3.70–10.06 percentage points. The 5% range is 0.44–7.36. A range alone cannot distinguish the logged pairs from the archival reconstruction. The checker compares individual cells against [primary estimates](../results/tables/primary_cells.csv).

For single bursts with fixed scaling, the duration-matched means are 8.50 and 2.33 points on U and M. Dividing the snippets by their root mean square before the shared gain and taper reduces the gaps to 0.43 and 0.38. These values come from [M1 per-seed measurements](../results/tables/M1_seeds.csv).

Offline verification checks manifests, seed-level measurements, shared inputs, mask identities, paired resampling, comparator selection and Holm decisions. The four-rule export contains 76,680 AP values. Its 26,838 shared AP scores and 13,419 shared 3b-std masks agree with the control run. The M1 comparison contains 3,834 AP values. See the [result index](../RESULTS.md) and [execution record](../recorded/RUN_STATUS.md).

Only the raw workflow recomputes model scores from time series. Fitted R1 weights are excluded from the release. A new fit may differ even with fixed seeds. Historical full sweeps and system timings have separate inputs and commands in the bundled dependency. Timing and approximate search results depend on hardware, software and workload. The source bootstrap and sign-flip test use different assumptions and can yield different decisions. See [the experiment map](../PROTOCOL.md).

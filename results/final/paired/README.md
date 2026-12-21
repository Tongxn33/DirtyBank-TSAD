> **V1 result mapping.** This document describes the archived inputs. See the [current results](../../../RESULTS.md) for the logged pairs, the chronological comparison and the M1 control.

# Table 2(a) — fixed-suffix comparisons

From the artifact root, run `python src/final_paired.py`. The script needs NumPy,
pandas and the cached outputs of `revision_locked.py` and `evidence_contrasts.py`.
It checks the archived long-form scores in
`results/stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv` against
all 639 nested run files in the adjacent `runs/` tree. These runs also supply
each filter's clean AP. The reconstructed effects, intervals, source counts
and rankings are checked against `results/evidence/paired*.csv` and
`results/revision/locked_cost_gain.csv`.

## Design and units

The same 129 U targets from 15 sources and 84 M targets from 10 sources appear
in all nine representation × morphology combinations per split. Each of the
5,751 file × seed × representation × morphology records pairs three donor
protocols at 20% nominal contamination. The benchmark holds the evaluation
suffix, sampled reference positions and injection schedule fixed within a
record. ES uses earlier events, CS uses rescaled cross-series events and
naive reuses evaluation events. The clean baseline is shared. This analysis
estimates differences between the resulting protocols, including differences
in event selection and scaling. It does not isolate donor identity.

Scores are on a 0–100 scale and differences are in percentage points. Average
the three paired seed effects (2027–2029) within each file, then take an
equal-weight mean across files. Each selected file in a split has a distinct
SHA-256 digest. File and digest weighting therefore agree here. Elsewhere,
digest weighting gives each distinct file content equal weight after averaging
copies. `source_mean` gives each represented source equal weight after averaging
its files. The 18 cells reuse targets and sources.

## Outputs

| File | Contents |
| --- | --- |
| `targets.csv` | 1,917 file-level records after averaging seeds. The last three columns give 3a minus 3b-std under naive and ES, followed by the difference of those contrasts. |
| `sources.csv` | 225 source × cell records. Includes file count, source means, Dirty leave-one-source-out estimates (`AP_loso`, `VUS_loso`) and source ranking contrasts (`rank_*`). Omission changes aggregation only. |
| `inference.csv` | 18 Dirty CS−ES differences per metric (AP and VUS-PR), source counts and sensitivity to weighting, source omission and inference procedure. |
| `filters.csv` | All 18 paired AP contrasts for each of 3a, 3b-std and 3b-IQR. Each estimate has a marginal paired 95% interval with suffixes `_lo` and `_hi`. |
| `filter_summary.csv` | Unweighted summaries over six cells per morphology or all 18. Minima, medians and maxima are computed separately for each column. |
| `rankings.csv` | 3a minus 3b-std under naive and ES, with the paired relative shift, uncertainty and ranking diagnostics in all 18 cells. |

## Filter effects and rankings

For filter h, Δ is AP(h) − AP(Dirty) at the indicated rate. A negative
`delta0` represents a clean-history cost. For each donor protocol let
G20 = Δ20 − Δ0. The signed gaps `D_dirty` and `D_filtered` measure CS−ES
AP before and after filtering. Within a cell,

    reduction = D_dirty − D_filtered = Δ20(ES) − Δ20(CS) = G20(ES) − G20(CS).

These are algebraically equivalent views of the same contrast. Compute the
paired difference before constructing intervals or summarizing cells. The
identity need not hold for separately computed medians. `narrowed` counts
cells with a smaller absolute gap. `both_improve` and `both_lose` require
both Δ20 values to be strictly positive or strictly negative, respectively.
`CS_loss_positive_G20` requires Δ20(CS) < 0 and G20(CS) > 0 simultaneously.

For ranking, let a be AP(3a) − AP(3b-std). `flip` indicates opposite nonzero
signs of the unrounded naive and ES file means of a. `near_tie` flags
|a| < 0.5 pp for either mean. This descriptive cutoff has no inferential
role. `shift` is a(naive) − a(ES). A shift can be distinguishable from
zero while one or both rankings remain uncertain. Flags ending in
`_excludes_zero` use marginal intervals. `shift_holm18` uses all 18 shifts,
including cells without a change of sign.

## Source-level inference

The primary bootstrap treats sources as independent, exchangeable clusters
within a split. It retains dependence among files from one source. Draw as
many whole sources as observed with replacement in lexicographic source order
using NumPy's `default_rng(2027)`. Use the same draws across paired quantities.
Divide the sum of the sampled source contributions by the corresponding total
file count in each draw. The 2.5th and 97.5th percentiles of B = 10,000 draws
are marginal intervals. The two-sided bootstrap tail measure is

    p = min(1, 2 × (1 + min(count(draw ≤ 0), count(draw ≥ 0))) / (B + 1)).

The one-million-draw check (`p_1M`) extends the same stream to assess Monte
Carlo error. It does not increase the number of independent sources.

For the exploratory sign-flip analysis, let S_g be the sum of paired file
differences for source g. The null requires invariance under independent
sign changes of S_g conditional on source sizes, as with independent source
contributions each symmetric about zero. A zero overall mean alone is
insufficient. Enumerate all 32,768 sign vectors for U and 1,024 for M.
For each vector e, compare |sum(e_g S_g)| to |sum(S_g)|. The common file
denominator cancels. `p_sign` is the fraction at least as extreme, including
ties (absolute tolerance 1e−9 on sums). This is exhaustive under the stated
symmetry assumption. Donor protocols were not randomly assigned.

Apply Holm to each 18-cell Dirty family separately by metric and inference
procedure, using unrounded tail probabilities. The 18 shifts form a distinct
exploratory family. No additional adjusted decisions are made for the
per-filter marginal intervals. Small source counts and uneven sizes limit
the interpretation of tail probabilities.

## Quick checks

- At 5%, the 10,000-draw and million-draw procedures select the same 14 AP
  and 16 VUS-PR cells after Holm. Sign flips select four cells per metric.
  All 18 AP gaps remain positive after each source omission and under equal
  source weights.
- 3a has positive G20 in 14 CS cells and loses to Dirty in 16, with 12
  satisfying both conditions. It loses in four ES cells.
- 3b-std narrows the gap in all 18 cells. Both protocols improve in 14.
  Gap reductions span 2.69–7.15 pp for M1, 2.69–7.05 for M2 and
  0.43–1.00 for M3.
- Of 11 mean order changes, five involve a near tie. Nine have both
  protocol-specific marginal intervals covering zero. None has both
  excluding zero. The shift interval excludes zero in nine of the 11.
  Three of the 11 survive correction across all 18 shifts.

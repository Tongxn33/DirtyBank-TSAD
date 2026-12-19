# M3 control for donor-event reuse

This exploratory R3 check compares three histories on each selected target and seed. It tests how much the paired gap changes when a cross-series donor protocol reproduces the same-series pattern of repeated original events and uses similar event lengths. It does not isolate either mechanism. Neither the model nor any hyperparameter is fitted in this analysis.

## Running the analysis

From the root of the artifact, a CPU-only check reconstructs the event assignment from the archived injection coordinates and verifies all five derived tables against the scores. It uses the Python scientific stack listed in the artifact. It does not use the original waveforms.

```sh
python -B src/v6_reuse_summary.py --check
```

To rescore the waveforms, set `TSBAD_DATA_DIR` to the directory containing the TSB-AD-U and TSB-AD-M folders. The input loader checks the SHA-256 of each CSV used. A local GNU C++17 compiler on x86-64 Linux builds a single-threaded distance routine in a temporary directory. No compiled binary is included. Test the kernel independently with the first command below. The same validation runs before scoring.

```sh
python -B src/v6_reuse_kernel.py
python -B src/v6_reuse.py --run --workers 4 --force
python -B src/v6_reuse_summary.py
python -B src/v6_reuse_summary.py --check
```

Run the scoring commands in a separate copy to keep the shipped scores intact. Omit `--force` only to resume an interrupted run with the same inputs, code and environment. Intermediate per-target, per-seed files go in `results/v6/reuse/parts/`. Workers process one file-seed pair or one of its three arms at a time. Larger jobs also cache masks and blocks of scores for resuming. The original run used Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, and g++ 11.4.0 on CPU. The matching seed and ordering are explicit. Use these versions for exact replay in case the solver resolves equal optima differently.

## Target selection

Use the 213 paired targets, original evaluation suffixes, M3 at 20% nominal contamination, seeds 2027–2029, 16 slots per prefix and the same reference starts as Table 2(a). For each file and seed, count distinct ES events by donor filename and start/stop. Build the same pool of eligible CS events as in the main contrast. Exclude a target for all seeds if, for any seed, there are too few eligible peer events to map each distinct ES event to a different CS event. This excludes one LTDB multivariate target, whose six eligible events cannot match 13–15 distinct ES draws. All 129 U and 83 other M targets remain eligible.

To limit CPU work while retaining every source in each split, order feasible targets within each source by the score-independent cost proxy

```
H * (Q + min(H, 2048)) * (C + 8)
```

where H and Q are prefix and suffix lengths and C is channel count. The additive 8 approximates fixed window-handling work. Break ties by filename. Take the least expensive file and up to two more in order if each costs at most 1.5 billion proxy units. This selects 33 U files from 15 sources and 18 M files from 10 sources. The remaining 161 feasible targets are outside the budget. The resulting sample favors smaller inputs and is not a random sample of the 213 targets. All 51 selected files have anomaly-overlapping queries. Three U files without normal queries are retained here because the reported metrics do not require a normal-only comparison.

## Event matching

The ES and CS controls replay the recorded choices in `results/evidence/injection_slots.csv`. As in the main protocol, an event is a maximal positive-label run. Use the deduplicated, source- and channel-count-matched peer pool, exclude the target digest and retain events at least min(8, slot length) long if any qualify. All M3 slots have the same length within a file and seed.

For each target and seed, list the distinct original ES events in order of first appearance. Permute eligible peer events with NumPy default_rng at the recorded CS waveform seed plus 91001 to resolve ties without favoring manifest order. Use SciPy linear_sum_assignment to minimize the sum of absolute log length ratios across distinct events. A peer can supply several different events. No event can represent two distinct ES events. Assign every repeated ES draw to the corresponding repeated peer event. For each slot preserve the original CS amplitude factor. Transfer its crop or reflection offset u to floor((u + 0.5) * m_new / m_old), where m counts possible offsets for that event. Preserve peer scaling, clipping at ±50 before mapping to the target, reflection when the segment is too short, and the cosine edge taper.

This intervention changes event identity, lengths and sometimes reflection status along with repetition. It does not fix waveform similarity. Reusing an event across slots is distinct from reflecting a short segment within a slot. The assignment table records both.

## Distance, filtering and summaries

Run all three arms through the same CPU code. Use W=96, stride one, raw windows with the clean prefix HB fit fixed for both references and queries, and no additional distance cap. Scale float32 coordinates by 1/sqrt(96 C). Bank-to-bank distances use the existing flatten_windows_at conversion. Query-to-bank inputs are both scaled by the same NumPy float64 scalar before storage in float32. The two conversion paths can differ in the last bit. Compute Euclidean distances by adding squared coordinate differences in double precision and returning float32 distances. The CPU kernel reuses the parts of overlapping sums and never subtracts squared norms. Exact ties in these float32 distances favor earlier reference starts. Each query receives the mean of its three nearest distances. For 3b-std apply the eight-block rule in the paper before search. Use all windows covering each point to form point scores and compute AP on the original suffix. Hit measures the fraction of raw top-three neighbor positions occupied by injected references, averaged over anomaly-overlapping queries.

For both CS arms, gap = Dirty AP on that arm minus ES Dirty AP. Filtered gap uses 3b-std. Reduction = gap minus filtered gap. Excess ES hit = ES hit minus that arm’s hit. Change measures the matched value minus the ordinary CS value, paired before averaging. All AP and hit rates are on a 0–100 scale, and differences are in percentage points. Average the three seeds within each target, then files equally. Percentile intervals are marginal 95% intervals using 10,000 draws of whole sources with replacement, NumPy default_rng seed 2027 per split. As in the paper, they assume independent, exchangeable sources and condition on this workload. No multiplicity-adjusted decision is inferred.

## Files

- `coverage.csv` lists eligibility, cohort selection and cost for all 639 target-seed pairs.
- `assignments.csv` lists the three event choices, offsets, lengths via half-open intervals, reflection flags and amplitude for each of 2,448 selected slots. The amplitude column belongs to the two CS arms. Original ES amplitudes are in the main injection trace.
- `scores.csv` stores the 153 complete three-arm evaluations. The optional parts directory is not needed to verify them.
- `controls.csv` compares ES and ordinary CS with the archived GPU query diagnostic on the identical target, seed and suffix. It records signed CPU minus GPU differences. Reduction order and tie-breaking can change the recovered identifiers. All paired effects here use the CPU reruns for both controls.
- `targets.csv` stores file means and paired contrasts. `estimates.csv` reports their file-weighted means, source bootstrap intervals and equal-source means.

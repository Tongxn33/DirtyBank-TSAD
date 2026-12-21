> **V1 result mapping.** This document describes the archived inputs. See the [current results](RESULTS.md) for the logged pairs, the chronological comparison and the M1 control.

# Reconstructing the common-suffix experiment

Figure 1, Algorithm 1 and Table 2(a) compare three ways to contaminate the same history. Fixing a target, seed and placement fixes the evaluation suffix, the injected intervals and the reference starts. Donors, their waveforms and their transformations can differ. The contrast therefore measures the effect of the **construction procedure**. It cannot attribute the entire change to whether a donor came from the target series.

## Reading Algorithm 1

The algorithm describes the matched 20% experiment. The separate rate sweeps in Table 5 use their own eligible targets and suffixes. Each call fixes one file, seed, placement and track. The loop emits a record for each donor pool. We identify each record by file, seed, placement, pool and track. These correspond to `file`, `seed`, `morph`, `donor_mode` and `backbone` in the score table. Include `split` when joining records. The exposure triple is reconstructed from each schedule, independent of the detector.

1. Lines 1–2 fix the prefix, raw ES suffix and reference positions and score the clean baseline shared across donor pools and placements. R1 trains on the prefix once per file and seed. R2 caches the clean scores and frozen embeddings once per file. R3 fits HB on the original prefix for the shared clean score.
2. Lines 3–4 draw one schedule per file, seed and placement and compute point, window and sampled-bank exposure from that schedule. Each pool has a separate waveform stream. No stream depends on the representation. The integer seed formulas appear below.
3. Lines 5–8 fill the same slots in a fresh copy of the prefix for each pool. All three calls to score the injected histories use the same raw suffix and reference starts. R1 re-encodes the injected bank. R2 updates only affected references. Both reuse the cached queries. R3 fits HB again on the injected prefix, transforms both the bank and the suffix with that fit, and caps scaled values at ±1,000,000. This operation is distinct from the clipping in the CS donor map.
4. The [scoring implementation](src/stage4_exp_A1_leakage_isolation.py) computes the unfiltered 3-NN score and 3a at query time. For 3b it uses the [bank mask](src/macro_defenses.py). The clean control is the score from the untouched prefix. The auxiliary oracle column has a different interpretation below.

For Equations (2)–(3), `make_block_slices` uses floor boundaries. The fourth of ten minima defines 3a. For 3b, discard the reference's whole block, then take the third of the seven remaining minima. The scale is the maximum of 1.4826 times the raw MAD, the variant term and 1e−8. The variant term is 0.25 times the population standard deviation or the IQR divided by 1.349. The 65th percentile sets a lower bound on the threshold, with linear interpolation and ties retained. After pruning, apply ordinary 3-NN. The implementation passes through very small banks if there are fewer than eight initial or five surviving references. The experiment supplies at least ten references to these temporal baselines.

The [Figure 1 instructions](src/paired_figure/README.md) identify the target, donor events and reflection offsets. They explain how to reproduce all 18 paired differences and their source bootstrap intervals.

## Replaying the experiment

Run the following commands from the root of a Git checkout or the extracted [complete archive](README.md#rebuild-the-evidence-from-archived-measurements). Both contain the EventSplit run records and query measurements used here. Install the [main Python dependencies](requirements.txt) first. Neither command needs a GPU or encoder weights.

**Check the archived trace offline.** This reads the saved records without modifying them. The check covers 213 targets, 5,751 histories, 40,257 slots and 17,253 scores.

```bash
python src/evidence_injections.py --check
```

**Rebuild the trace from raw signals (optional).** In a separate writable copy, set `TSBAD_DATA_DIR` to the directory containing the extracted `TSB-AD-U` and `TSB-AD-M` folders. Keep the bundled `results/` tree for comparison. This command replaces the four `results/evidence/injection_*.csv` files.

```bash
python src/evidence_injections.py --rebuild
```

The first command replays the discrete choices and amplitude draws using the supplied event boundaries. It checks the cohort against the ES and CS records, all 17,253 score keys and the common clean scores, and compares point, window and reference contamination against the separately saved query experiment. The second command reads and hashes all 530 evaluation files. It reconstructs the history values from the selected event coordinates, checks exact equality against the [original injection function](src/stage4_exp_A1_leakage_isolation.py), and checks clipping effects against [the clipping audit](results/revision/locked_clipping.csv). These are deterministic reconstructions from the experimental seeds. They are not execution logs of the original scoring jobs. The archived grid has no missing or duplicated score keys. It does not record how many attempts preceded each completed job.

## Following one measurement

All indices are zero-based. Stops are exclusive and refer to the original series, including its training prefix. The join key for an injection is `(split, file, seed, morph, donor_mode)`. All three representations use the same reference starts, raw suffix and injected signal, so one trace row joins to three rows of [the paired score table](results/stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv). Each seed has nine conditions per target. The 213 targets yield 5,751 histories and 40,257 individual slots.

| File under [results/evidence](results/evidence) | Unit and fields |
|---|---|
| [injection_files.csv](results/evidence/injection_files.csv) | All 530 evaluation files in manifest order. Prefix and suffix positive counts, initial eligibility, first eligible representative per digest, and inclusion or first exclusion reason for the paired cohort. Join on `split, file` to [the manifest](data/CLEAN_MANIFEST.json) for SHA-256, channel count, source and length. |
| [injection_events.csv](results/evidence/injection_events.csv) | A maximal run of positive labels in an eligible representative's suffix. Event order within each file is chronological. |
| [injection_cells.csv](results/evidence/injection_cells.csv) | One injected history. History and evaluation boundaries, RNG seeds, pool size, contaminated counts and percentages, and an auxiliary R3 fallback flag. |
| [injection_slots.csv](results/evidence/injection_slots.csv) | One burst. The key plus `slot` identifies the target interval, eligible event count, index in the filtered pool, donor file and event interval, crop or reflection phase, and amplitude multiplier. Join `split, donor_file, event_start, event_stop` to the event table. |

## Selecting targets and donors

Work separately in the U and M evaluation splits. Use the last CSV column for labels. Read the signal in float64 with the original column order. The loader handles missing values by forward fill, backward fill and then zero fill. Let the nominal split be `tr`, and let `T` be the series length. Initial eligibility requires a prefix of at least 500 points with no positive labels, followed by at least 128 points containing both labels. In `target_status`, failures of this initial check precede digest, peer, event-count and evaluation-suffix exclusions.

For the paired target cohort, discard all members of any repeated whole-file SHA-256 group in the evaluation split. A target needs another eligible series of the same source and channel count. Let the ordered anomaly events in the target's post-prefix interval be numbered from zero. Given at least two such events, set `k = floor(number_of_events / 2)`. Let `cut` be the floor of the midpoint between the exclusive end of event `k-1` and the start of event `k`. Require the suffix `[cut, T)` to have at least 128 points and both labels. These restrictions produce 129 U targets from 15 sources and 84 M targets from 10 sources. All three donor pools use this evaluation suffix.

* **Naive** draws from events in the evaluation suffix itself. This deliberate reuse is a stress test.
* **ES** draws from the target's first `k` post-prefix events. No ES event intersects the evaluation suffix.
* **CS** retains the first initially eligible file per digest in manifest order, excludes the target digest, and pools events from all remaining representatives with the target's source and channel count. It uses the donor's entire post-prefix interval. Test separation is specific to each target. A peer event can be evaluated when that peer itself becomes a target. See [the role and schema audit](results/v6/controls/README.md). Matching channels by column index does not ensure matching semantics.

For CS, fit a separate location and scale for each channel on each clean prefix. Location is the median. Scale is the maximum of 1.4826 times the median absolute deviation, the interquartile range divided by 1.349, and `0.001 × (1 + abs(median))`. Quartiles use NumPy's linear interpolation. The positive floor covers constant channels. Subtract the donor location, divide by the donor scale, clip to [−50, 50], multiply by the target scale and add the target location. The two same-series pools use the original waveform. These rules apply to the common-suffix comparison. The full CS sweep in Table 5 evaluates from `tr` and can include multiple peer files with the same digest.

## Placing and filling slots

Use [sample_burst_schedule](src/stage4_exp_A1_leakage_isolation.py) for intervals and [make_fault_snippet and splice_smooth](src/task2_b2_paano_complete.py) for waveforms. The following pseudocode is specific to the paired experiment at 20%. Integer draws `I(a,b)` include `a` and exclude `b`. Each generator is NumPy `default_rng` (PCG64). Python `round` uses ties to even.

```text
H = tr
L = max(16, min(round(0.20*H), floor(0.40*H)))
f = int(SHA256(UTF8(file)).hexdigest()[:8], 16) mod 99991
for seed in [2027, 2028, 2029]:
  for m in [0, 1, 2]:
    base = 100003*seed + f + 97*m
    initialize position generator with base + 11
    if m == 0:                                     # M1
      lo = floor(0.10*H)
      put length L at I(lo, max(lo+1, floor(0.90*H)-L))
    if m == 1:                                     # M2
      d = max(4, L // 4)
      span = min(H-20, max(4*(d+6), floor(0.24*H)))
      lo = floor(0.05*H)
      anchor = I(lo, max(lo+1, H-lo-span))
      w = span // 4
      for j in [0, 1, 2, 3]:
        a = anchor + j*w
        b = min(H-d, a+max(1,w-d))
        put length d at I(a, max(a+1,b))
    if m == 2:                                     # M3
      d = max(3, round(L/16))
      edges = linspace(0,H,9,dtype=int64)
      for each consecutive pair (a,b) of edges:
        h = (a+b) // 2
        put length d at I(a, max(a+1,h-d))
        put length d at I(h, max(h+1,b-d))
    for i, mode in enumerate([naive, ES, CS]):
      initialize waveform generator with base + 700 + i
      start with an untouched copy of the prefix
      fill the same slots in their original order
```

For each slot of length `d`, filter that mode's ordered pool to events at least `min(8,d)` points long. Use the entire pool if this leaves no event. Draw one event uniformly with replacement from that list. Thus a file with more qualifying events receives more probability mass. For an event of length `n ≥ d`, draw a crop offset with `I(0,n-d+1)`. Otherwise concatenate the event and its time reversal, choose a phase with `I(0,2*n)`, and repeat from that phase until the slot is full. A singleton has period one and uses `I(0,1)`. Both ends of a reflected sequence repeat. Each slot consumes an event draw, an offset draw and an amplitude draw in order, even when a draw has only one possible value.

Scale the snippet's deviations from the target prefix median by one uniform draw in [0.9, 1.1). For `r = min(6,d // 4)` of at least two, the snippet weights at the leading edge are `(1 - cos(pi*(j+0.5)/r))/2` for `j = 0,…,r-1`. Reverse those weights at the trailing edge. The original signal gets the complementary weight. Replace the interior directly. For shorter edges replace the entire slot. Count every slot position, including the fades, as contaminated.

## Exposure and outcome definitions

The point denominator is `H`. A window is contaminated if its 96 positions include at least one injected point. There are `N = H-95` windows. The bank uses `linspace(0,N-1,min(2048,N),dtype=int64)` as starts. The window and bank denominators are `N` and `min(2048,N)`, respectively. Each percentage is 100 times the corresponding contaminated count divided by its own denominator.

Table 2(a) also reports 3b-std gap reduction from results/final/paired/filters.csv. Within a file and seed subtract the CS minus ES filtered AP gap from the corresponding Dirty gap. Average seeds by file, then files equally. The shared clean cost cancels. The [event-reuse control](results/v6/reuse/README.md) is a separate exploratory subset.

Table 2(a) uses `dirty20_AP - clean0_dirty_AP` for the within-mode change and compares `dirty20_AP` between CS and ES. Neither quantity uses the auxiliary column `orcb_AP`. For R1 and R2 this column uses pre-injection references. For R3 in the archived common-suffix run, the auxiliary comparison instead refits the scale on the injected prefix and resamples up to 2,048 unaffected windows. With fewer than five unaffected windows it returns Dirty. The column `r3_aux_fallback` flags this case in 123 target–seed combinations for M3 (43 targets, three donor modes each). The fixed-position restoration in Table 5 and the fixed-scale distance comparison in §5.2 use separate runs.

## Interpreting exposure and paired effects

[Exposure distributions](results/final/exposure/README.md) count one history per protocol, file, seed, placement and rate, with one shared clean run. Protocols can share targets. For the common suffix the three donor pools share the schedule, so each target and seed contributes one M3 saturation indicator. The sensitivity analysis excludes all 41 targets with a fully affected sampled bank in at least one seed. All three placements use the same remaining targets. This exclusion differs from the auxiliary R3 oracle fallback above.

[Per-target, per-source and per-cell estimates](results/final/paired/README.md) link the common clean score to the paired filter effects and donor gaps. [The implementation map](results/final/batch/README.md) distinguishes the common-suffix and full-sweep numerical paths. [Fixed-scale diagnostics](results/final/diagnostics/README.md) restrict the query and point comparisons to targets having both kinds of query.

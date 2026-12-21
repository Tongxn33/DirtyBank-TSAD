> **V1 result mapping.** This document describes the archived inputs. See the [current results](../../../RESULTS.md) for the logged pairs, the chronological comparison and the M1 control.

# Paired workload diagnostics

Use the artifact root as the current working directory. The released scores and the header signatures suffice for offline analysis.

~~~bash
python -B src/v6_controls.py
python -B src/v6_neighbors.py
~~~

With the original data available under TSBAD_DATA_DIR, add --raw to either command to refresh the corresponding raw input. Refreshes replace files in this directory. The first command checks the SHA-256 of all 530 uncompressed evaluation CSVs before hashing the ordered signal header strings. The second uses the 172 SWaT CSV and the CPU FAISS dependency. Use a separate working copy for fresh measurements.

## Target isolation and construction

- headers.csv stores the original file digest and a SHA-256 of the JSON list of stripped, ordered CSV signal names excluding the final label. Equality is a reproducible schema check. Neither alignment nor a mismatch establishes sensor identity.
- history.csv has one row per target, seed, placement and donor pool (ES or CS). A slot counts as peer_suffix only if its entire CS donor event falls within the donor's own paired evaluation suffix. An event identity is the tuple of split, donor file and half-open event offsets. Tiling reflects one short event to fill a slot. Repeated draws can use different crops, phases and amplitudes. Slot coordinates come from the deterministic replay described in INJECTION_PROTOCOL.md.
- The 213 paired targets are singleton whole-file digests within their respective evaluation splits. For each recipient, ES uses only earlier events and CS excludes that recipient's digest. Labels define pools. The protocol does not reserve other recipients' suffixes globally. There is no joint training on those files.

## File-level effects

sensitivity.csv starts with results/final/paired/targets.csv, which averages seeds within a file. AP_delta is unfiltered CS minus ES. Reduction subtracts the corresponding 3b-std gap, in AP percentage points. abs_diff subtracts the absolute filtered gap from the absolute unfiltered gap within each file before averaging. The three statistics answer different questions. Positive counts use a tolerance of 1e-9 pp. The low and high columns are source bootstrap percentiles on the file mean, using sorted source names, 10,000 draws and seed 2027. Minimum and maximum leave-one-source-out estimates recompute the file average. Removing a source does not rebuild a donor pool or refit a model. sources.csv records source counts and reductions.

All restrictions below are post hoc. Changing the target population can change a comparison independently of the factor being studied. Do not compare marginal interval significance as a test of the difference between two effects. No additional confirmatory family is claimed.

- no_reflection requires no reflected slot under either pool for any seed of that placement. M1 leaves seven U files and one M file. Intervals are omitted when fewer than four sources remain. The remaining intervals are exploratory.
- same_headers excludes an M target if any CS draw in any placement or seed has a different ordered signal header.
- single and multiple split M3 by the number of eligible ES candidates, calculated before sampling with replacement. This also changes source composition. Check results/v6/reuse for the separate matched comparison.

## Numerical reference for retrieval

swat_neighbors.csv records a CPU spot check. Use the same float32 inputs, 50,000 reference starts and 30 channels as Section 6. For each of the three labeled batches and the timing batch, choose 16 evenly spaced query starts, including endpoints. Combine these 64 queries for each FlatL2 call on one CPU thread. Set distance_compute_blas_threshold to 1 (low) or 1,000,000,000 (high). For comparison, SciPy cdist computes direct squared distances in double precision over the same float32 vectors. Resolve ties in the double-precision result by increasing bank index. ref0 through ref2 are these IDs, d3sq and d4sq the third and fourth squared distances. id0 through id2 are the FlatL2 IDs, sq0 through sq2 their recomputed double-precision squared distances. This diagnostic depends on the FAISS build and batch shape. It is separate from the full 10,000-query trials in Table 8 and Panel 4, and does not establish the cause of every identifier change.

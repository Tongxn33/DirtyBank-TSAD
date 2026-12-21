# Execution record and limits

The time-series inputs and historical output tables are the same as those in the accompanying input snapshot. The new export has its own identifiers, metrics and fits. Only completed records are used for analysis.

| Stage | Expected complete records | One record represents |
| --- | ---: | --- |
| Input file checks | 530 | One listed CSV, including duplicates |
| Fit and embedding provenance | 2,464 | 616 file/design pairs with three R1 fits and one R2 cache each |
| Chronological measurements | 2,015 | 1,209 R1 fits and 403 files each for R2 and R3 |
| Paired measurements | 1,917 | 213 targets × 3 seeds × 3 representations |
| Alternative peer rule | 90 | 10 U targets × 3 seeds × 3 representations |
| Scale and distance diagnostic | 639 | 213 targets × 3 seeds with six measured arm/placement pairs each |

The execution was paused. On resumption, the old worker processes had exited. The run resumed from 1,992 complete chronological score records, 1,991 corresponding metric records, 1,911 paired records and 636 scaling records. Incomplete in-memory work was discarded. The same frozen weights, embeddings, history schedules and seeds were reused. No data-dependent retry rule was used. The per-record files are authoritative for successful outcomes. The project does not provide a complete worker-by-worker retry history.

An early isolated Chronos-2 validation used a different context for loading the model. We repeated the comparison using the scoring context and checked sampled batches of eight stored embedding arrays against ordinary execution. The final results are in `gpu_validation.json`. The accelerated VUS-PR implementation was compared with the upstream evaluator on synthetic test cases and real point scores. See `metric_validation.json`.

An additional replay of SMAP 165 (R1, seed 2027) reproduced all 159 AP values and all pruning masks and window-score hashes of that new record. The archived 20% M3 peer score with 3b-std was 58.57 AP, compared with 30.72 in the new run. The historical weights and actual draw logs are unavailable. Evidence about the two new donor rules does not explain every individual score difference. See `R1_checkpoint_check.json`.

The original archive is retained for historical comparisons, including the original 20% paired score table, source sign flips, query diagnostics, full-cohort sweeps and all unaffected figures. Its slot tables are seed-based reconstructions. The added recorded-arm and alternative-rule results have explicit execution records and distinct paths.

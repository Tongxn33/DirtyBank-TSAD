> **V1 result mapping.** This document describes the archived inputs. See the [current results](../../RESULTS.md) for the logged pairs, the chronological comparison and the M1 control.

# Figure 1 — Paired donor protocols

## Verify or redraw

Run these commands from the benchmark root. The check only needs NumPy and the Python standard library. It verifies the example against the event, slot and exposure records, replays the three injections and reconstructs all 18 AP contrasts and 36 interval endpoints from 225 source rows.

    python -B src/paired_figure/check_inputs.py --check
    PVLDB_FONT_DIR=/path/to/fonts python -B src/render_approved_figures.py 1

The renderer uses the benchmark's NumPy, pandas and Matplotlib environment. It writes the PDF and a 432 dpi PNG in results/approved_figures/ without replacing the supplied manuscript figure. It needs Times New Roman and Arial in regular and bold weights and Cambria Math. PVLDB_FONT_DIR is optional if these fonts are already installed. The original export used Python 3.10.12, NumPy 2.2.6 and Matplotlib 3.10.7. Other rendering libraries or fonts can change the PDF bytes. The physical size is 499.38 × 183.76 PDF points.

For an optional reconstruction from the original TSB-AD-U CSVs, use the directory containing NEK files 283 and 279. The extractor verifies file hashes against the manifest and reads the paired trace. It only writes to a new output file.

    python -B src/paired_figure/extract_example.py . /path/to/TSB-AD-U --out example_check.json
    cmp example_check.json src/paired_figure/example.json

## Panel (a)

The worked example uses TSB-AD-U NEK file 283 and seed 2027, with a single M1 slot at 20% nominal contamination. It was chosen for visual clarity without using file-level AP. It illustrates the protocol and does not estimate a typical loss.

Time indices are zero-based, with exclusive upper endpoints in the ranges below. The rows share the complete 1,073-sample timeline. The reference history is [0, 500), the earlier period is [500, 886) and the fixed test suffix is [886, 1073). The original and injected series coincide outside the pink slot [214, 314). With width 96, that slot intersects 195 of the 405 reference windows. Twelve ticks illustrate shared starts.

| Protocol | NEK file | Native event | Length | Phase offset |
|---|---|---|---:|---:|
| EventSplit | 283 | [777, 802) | 25 | 11 |
| CrossSeries | 279 | [974, 1065) | 91 | 29 |
| Naive | 283 | [970, 1065) | 95 | 96 |

The dashed frames mark the donors. The peer appears in a separate enlarged inset covering [948, 1073) of file 279 after robust mapping to the target scale. The inset has its own time axis. For each donor, the sampler repeats the event and its reversal, takes 100 points from the logged phase, applies the logged amplitude factor around the clean target median and blends the six samples at each edge with a cosine taper.

The cached example.json contains the signals for this illustration. Checking the cache requires no raw data. The optional extraction independently reconstructs it from the original records. No smoothing or noise is added for display.

## Panel (b)

The forest plot uses results/final/paired/inference.csv and sources.csv. The 129 univariate files belong to 15 sources and the 84 multivariate files to 10. Each file contributes the average of three paired seed effects. Points are file-weighted means of CS minus ES AP in percentage points for unfiltered 3-NN. With the shared baseline, a positive difference implies a larger loss under ES.

The horizontal bars show marginal 95% source bootstrap percentile intervals. Each split uses 10,000 draws of whole sources with replacement, in lexicographic order with NumPy default_rng(2027). Each selected source mean is weighted by its file count. Holm adjustment and source sign flips are reported separately.

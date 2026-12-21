# Provenance and third-party material

This repository contains the DirtyBank-TSAD experiment programs, derived measurements, figure inputs and manuscript source for *Benchmarking Time-Series Anomaly Detection with Contaminated Reference Banks*. This release does not assign a new license to the authors' work. Third-party components retain their own terms.

## Time series and evaluation

- [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) provides the evaluation splits, names and time series used here. The original collections retain their respective terms. The repository includes file metadata, hashes, experimental records and the 1,073-point timeline of NEK file 283 and a mapped excerpt of NEK file 279 in the [Figure 1 example](https://github.com/Tongxn33/DirtyBank-TSAD/blob/V1/src/paired_figure/README.md). Obtain the complete CSV collections from the [data providers](docs/resources.md).
- The TSB-AD code and curation materials are distributed under the [Apache License 2.0](third_party_notices/Apache-2.0.txt). The benchmark uses [the upstream evaluator](https://github.com/TheDatumOrg/TSB-AD/blob/303dffb/TSB_AD/evaluation/basic_metrics.py). [The accelerated evaluator](https://github.com/Tongxn33/DirtyBank-TSAD/blob/V1/src/tsbad_vus_fast.py) caches score ranks to evaluate the same metric. [The audit implementation](https://github.com/Tongxn33/DirtyBank-TSAD/blob/V1/src/phase2_stream3_task22_audits.py) adapts the cluster weighting from [SAND](https://github.com/TheDatumOrg/TSB-AD/blob/303dffb/TSB_AD/models/SAND.py). These local implementations are maintained separately from upstream.

## Models and typesetting

- [PaAno](https://github.com/jinnnju/PaAno) and [Chronos-2](https://huggingface.co/amazon/chronos-2) are external dependencies. Obtain upstream model code and Chronos-2 weights from their maintainers under the applicable terms. The release includes R1 training and evaluation code, run metadata and scores. The fitted R1 state dictionaries are excluded. The complete archive also includes a frozen measurement dependency with its own notices.
- The manuscript directory contains the PVLDB style and ACM class and bibliography files. See the [template directory](paper_vldb2027/VLDB-Template-main/) for their original notices. The five vector figures are supplied for inspection and compilation. The optional redraw uses locally installed fonts. Standalone font files are excluded.

Bibliographic details for methods and datasets are in [references.bib](paper_vldb2027/VLDB-Template-main/references.bib).

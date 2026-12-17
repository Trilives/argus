# RCASR on ARGus

Code, data and research artifacts for **Risk-Controlled Applicability Set Retrieval for
Regulation-Grounded Construction-Site Visual Screening**.

RCASR selects which provisions apply to a site photograph. It combines a retrieval prior with
posteriors over 131 visual atoms, selecting a set under asymmetric miss/exposure costs at a target
width or under conformal risk control. ARGus supplies screening, retrieval agents and symbolic
judgements that trace back to regulatory clauses.

The [ARGus dataset](data/README.md) contains **1,000 construction-site images** for academic
research on visual safety screening. The [paper guide](docs/PAPER_ALIGNMENT.md) explains
which images have annotations and how the authors evaluated the method.

**Image use.** Please use the images only for non-commercial academic research. Direct
commercial enquiries to **China Construction Third Engineering Bureau (Shenzhen) Co., Ltd.**
(中建三局集团（深圳）有限公司), the image owner and first affiliation in the paper.
The repository maintainer cannot grant commercial permission. Existing licences remain in
effect. Check the [image use policy](docs/LICENSING.md) and [per-file terms](data/image_pool/manifest.csv)
before reuse.

## Start here

| Goal | Entry point |
|---|---|
| Explore documentation | [Documentation index](docs/README.md) |
| Read research plans in order | [Research plans and experiment map](docs/research/README.md) |
| Find results and their files | [Results overview](docs/RESULTS_OVERVIEW.md) · [Result files](results/README.md) |
| Inspect the image pool | [Data card](data/README.md) · [Combined manifest](data/image_pool/README.md) |
| Run inference | [Examples](examples/README.md) · [Models](MODELS.md) |
| Verify scores and frozen inputs | [Reproducibility](docs/REPRODUCIBILITY.md) |
| Understand company involvement and ownership | [Research disclosures](docs/RESEARCH_DISCLOSURES.md) |
| Verify the repository | [Verification guide](docs/VERIFICATION.md) |

## Install and verify

Run from the repository root with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run --locked python scripts/verify_release.py
uv run --locked --with pytest python -m pytest -q tests
uv run --locked python scripts/bootstrap_rule_library.py --check data/rules/rules_en.json
```

The offline verifier checks image hashes/subsets/metadata, release versions, local documentation
links, known snapshot exceptions and the complete public-file manifest. Tests require no models
or private credentials; tests requiring restricted inputs are explicitly skipped.

Recompute the included ARGus baseline metric from bundled labels and predictions:

```bash
uv run --locked python reproduce/score_grounded_violations.py \
  reproduce/gold_labels.json reproduce/predictions/R4_image_rules.jsonl
```

This yields **GV-F1 0.514** (430 true positives, 982 predictions, 691 gold violations).
See [label-only reproduction](reproduce/REPRODUCE.md) for the freeze and reliability report.

## Run RCASR

Serve a model with token log-probabilities using the [model instructions](MODELS.md), then:

```bash
export RCASR_EXTRACTOR_URL=http://localhost:8000/v1
export OPENAI_API_KEY=EMPTY
uv run --locked python run_rcasr.py examples/sample_images/P001.jpg --no-judge
uv run --locked python run_rcasr.py data/research_images/img_0004.jpg
```

These commands make model calls to your configured server. The [example guide](examples/README.md)
covers thresholds, judgement, the ARGus demo and gated third-party inputs. Optional dependency
groups are `serving` and `analysis`; install them for the workflows that need them.

## Included data

The [dataset manifest](data/image_pool/README.md) lists all 1,000 images, their annotation
status, checksums and licences. The [data card](data/README.md) describes the annotated
benchmark. The [40 demonstration files](examples/README.md) are listed separately.

Reviewers inspected every photograph and blurred the regions they marked for
faces, brand names, company logos and other identifying details. The public JPEGs contain no EXIF or GPS metadata.
Please [report possible missed redactions privately](docs/LICENSING.md#privacy)
using the image ID. The repository excludes unblurred source records,
site keys, full evidence records, robot frames and gated third-party images.

## Research scope

The primary comparison uses 346 photographs from 48 sites under 42 provisions, with site-grouped
cross-fitting. At matched width 3, recorded-violation recall rose from 0.515 (BM25) to 0.709.
The later width-2 arm kept BM25's width-3 recall while false alarms fell from 1.28 to 1.00 per image.
Its timing differs from the primary plan; revision analyses H1–H8 are post hoc. See
[analysis timing](docs/RESEARCH_DISCLOSURES.md#analysis-timing) and [results](results/README.md).

## Licence and citation

The [Apache-2.0 licence](LICENSE) covers software and rule representation.
[Image and annotation licences](docs/LICENSING.md) are listed separately.
See [research disclosures](docs/RESEARCH_DISCLOSURES.md) for ownership, delegated
upload, funding and company involvement.

Cite Wu, F.; Jiang, X.; Zhang, W.; Wang, B.; Gong, J.
*Risk-Controlled Applicability Set Retrieval for Regulation-Grounded Construction-Site Visual Screening*.
Buildings **2026**, 16(22), 4502. [Article DOI](https://doi.org/10.3390/buildings16224502).
Also cite the software/data archive [10.5281/zenodo.21535053](https://doi.org/10.5281/zenodo.21535053).
[CITATION.cff](CITATION.cff) contains both citations. The journal hosts the
[published supplementary material](https://www.mdpi.com/article/10.3390/buildings16224502/s1).

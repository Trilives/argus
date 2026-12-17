# Data

The ARGus dataset contains **1,000 construction-site images** for non-commercial
academic research. See the [image use policy](../docs/LICENSING.md) for commercial
enquiries and the [manifest](image_pool/manifest.csv) for each file’s licence.

## Files

- [Image index](image_pool/README.md) covers all dataset IDs, including source aliases.
- [Labelled images](gold_images/README.md) link to [annotations](../reproduce/gold_labels.json)
  by image ID. [Unlabelled images](research_images/README.md) have no benchmark labels.
- `rules/rules_en.json` contains 42 rules. `rules/rules_schema_en.json` defines their format.

## Evaluation gold set — data card

The repository includes the reviewed photographs and label-only annotations for the
frozen benchmark. Access to original photographs, full evidence records and site keys
requires a data-use agreement with the authors.

| Property | Value |
|---|---|
| Images | 500 (construction sites, Shenzhen regime) |
| Annotated image–rule pairs | 880 |
| Rules | 42, in 4 categories (OPN opening, EDG edge, BHV behaviour/PPE, CIV area) |
| Label per pair | evidence-based status (`compliant` / `non_compliant` / `undetermined`) |
| Reliability (100-image double-annotated subset) | Cohen's κ = 0.948; exact rule-set match = 0.77; mean Jaccard = 0.906 |
| Freeze | fixed under SHA-256 before the reported runs |

The primary RCASR evaluation uses the 346 site-assigned images from 48 sites (601 recorded
pairs, including 509 violations). The 154 images without site identity are treated separately.
Labels are not exhaustive; unrecorded provisions are not confirmed negatives.

**Headline results reproduced from this gold set** (see `../results/` for the machine-readable
summaries): retrieval hit@3 ladder 0.560 / 0.622 / 0.734 / 0.802 / 0.848 (R1 / SigLIP-2 / BM25 /
R3 / R4); best end-to-end GV-F1 0.514; oracle-rule judgement GV-F1 0.867.

The [40 demonstration images](../examples/README.md) are separate from the labelled benchmark.
The [example manifest](../examples/sample_images/manifest.csv) lists their checksums.
Each image directory contains an `anonymisation.json` file with review and processing checks.

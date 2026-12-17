# Image use and licensing

## Academic use and commercial enquiries

Please use the **1,000 construction-site images** and the demonstration photographs
only for non-commercial academic research. The owner is **China Construction Third
Engineering Bureau (Shenzhen) Co., Ltd.** (中建三局集团（深圳）有限公司), the first
institution listed in the [paper](https://doi.org/10.3390/buildings16224502).

Direct commercial enquiries to the company, including product development, paid services,
advertising and commercial redistribution. Identify the files and proposed use when
requesting written permission. The repository maintainer uploads files on behalf of
the first author and cannot grant commercial rights.

图片归中建三局集团（深圳）有限公司所有。请仅将图片用于非商业性学术研究。
商业使用请联系论文第一署名单位中建三局集团（深圳）有限公司。
超出已有许可范围的商业使用须事先取得公司书面授权。仓库维护者仅受托上传，无权代为批准商用。

## Existing licences

The academic-use request leaves existing permissions in effect. The
[manifest](../data/image_pool/manifest.csv) identifies the applicable licence for
each dataset image. Check the `license` field before use.

| Licence | Dataset files | Terms |
|---|---:|---|
| [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | 463 | Attribution required. Commercial use requires separate written permission from the company. |
| [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 519 | Attribution required. The licence permits commercial reuse. |
| [Apache-2.0](../LICENSE) | 18 | The original grant permits commercial reuse subject to its terms. |

See the [labelled image notice](../data/gold_images/LICENSE), [unlabelled image notice](../data/research_images/LICENSE)
and [file list for prior grants](../data/research_images/LICENSE_EXCEPTIONS.csv).
The [40 demonstration files](../examples/sample_images/LICENSE) retain Apache-2.0.
The [benchmark annotations](../reproduce/DATA_LICENSE) retain CC BY 4.0.
[Apache-2.0](../LICENSE) covers software and rule representation.
These notices grant no access to private source records, site keys or robot frames.
ConstructionSite-10k has separate access terms and its images are excluded.

## Privacy

Reviewers checked each image and blurred the faces, brand names, logos and other
identifying details they marked. Some details may remain visible. Do not try to identify
workers or sites. For a privacy concern, contact the corresponding author privately
using the [paper’s contact details](https://doi.org/10.3390/buildings16224502).
Include the image ID and approximate location in the frame. Please avoid posting
images or personal details in public issues.

See [research disclosures](RESEARCH_DISCLOSURES.md) for ownership and company involvement.

## Rule-library provenance

The historical `source_quote` field stores paraphrased English requirement summaries rather than the issuing standard documents. The code/representation licence does not assign ownership of underlying standards. No GB/JGJ/Shenzhen standard document is bundled. The published per-rule provenance is in [the results index](../results/README.md#data-audit).

The provenance audit identifies `R-BHV-007` and `R-CIV-016` as derived from the library's internal-source category. Their source descriptions and provenance are recorded with the rule library.

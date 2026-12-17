# Labelled construction-site images

These images form the annotated benchmark within the [1,000-image dataset](../README.md).
Please use them only for non-commercial academic research. The [image use policy](../../docs/LICENSING.md)
explains existing permissions and where to direct commercial enquiries.

The 500 benchmark photographs and their [labels](../../reproduce/gold_labels.json)
share the same `img_NNNN` IDs. See the [reliability report](../../reproduce/reliability_agreement.json)
for annotator agreement.

- **Privacy review.** Reviewers selected face and text regions for Gaussian blurring.
  The review focused on facial features while preserving visible safety equipment.
  `anonymisation.json` records region counts and pixel checks. These checks measure
  the effect of the selected masks and cannot detect missed regions.
- **Format.** JPEG, longest side at most 2048 px, re-encoded without EXIF or other metadata.
  `manifest.csv` lists each file's SHA-256 and size.
- **Score reproduction.** The study used the original photographs. Blurring
  and scaling change pixels, so re-running the models on these files will not reproduce every number
  exactly. The label-only gold and the released predictions reproduce the scores themselves.
- **Sites.** The primary evaluation covers 346 images from 48 sites. The other 154 lack
  site identifiers and appear in a separate analysis. Site keys are not released.
- **Licence.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see `LICENSE`). The
  photographs are operational inspection records of China Construction Third Engineering Bureau
  (Shenzhen) Co., Ltd. Do not attempt to identify the people shown.

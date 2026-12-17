# ARGus image manifest

The [manifest](manifest.csv) indexes **1,000 construction-site images**. The selection
contains 968 distinct source files by SHA-256 and 32 pairs of IDs with identical source
bytes. Account for these pairs when designing splits. The selection is fixed and
includes no crops.

| Field | Meaning |
|---|---|
| `image_id`, `release_relpath` | Anonymous filename and location in this repository |
| `subset` | `gold` for [labelled images](../gold_images/README.md), `research_unlabelled` for [unlabelled images](../research_images/README.md) |
| `width_px`, `height_px` | Released JPEG dimensions |
| `sha256`, `source_sha256` | Checksums of the released JPEG and private input, respectively |
| `source_byte_alias_of` | ID of the matching source when two records share input bytes |
| `license`, `license_url` | Licence for this file and link to its terms |
| `prior_public_release` | Category of an earlier grant, where applicable |

See the [image use policy](../../docs/LICENSING.md) for ownership, commercial enquiries
and privacy. Private paths, site identities and mappings to example files are withheld.

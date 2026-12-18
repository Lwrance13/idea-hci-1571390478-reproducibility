# Data provenance and redistribution notice

Source: **Dataset of Annotated Virtual Detection Line for Road Traffic
Monitoring**, Ivars Namatēvs, Roberts Kadiķis, Anatolijs Zencovs, Laura Leja and
Artis Dobrājs (2022), Zenodo, DOI
[10.5281/zenodo.6274296](https://doi.org/10.5281/zenodo.6274296).

The record's official metadata identifies the dataset license as
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
This notice preserves attribution and identifies our modifications; it does
not assign a new software license or imply endorsement by the dataset creators.

Official record and metadata:

- https://zenodo.org/records/6274296
- https://zenodo.org/api/records/6274296
- `Labels.zip`: 7,336,208 bytes, MD5 `b26462d3518e909c8bdfd026c1bfc383`
- `Data.zip`: 2,323,488,763 bytes, MD5 `41713510cf02168476243b5c45db3893`

The repository redistributes **derived numeric tables**, not raw imagery or
raw annotation files. Modifications include filename filtering, five-minute
aggregation, episode segmentation, chronological splitting, engineered
features, weighted proxy scores, training-only class thresholds, and saved
evaluation labels/predictions. These are not untouched source annotations and
are not calibrated physical-density measurements. Model outputs and annotations
remain distinguishable in their columns.

For raw-data reproduction download both official ZIP files, verify their
published checksums, extract paired files and follow the Notebook 0 builder.
The public record describes 74,108 files; the downloaded `Labels.zip` used in
this provenance check contains 17,470 `.npy` members. The study's local 17,470
label filenames match that archive after removal of `#` characters. Do not
silently equate the record's descriptive total with the analyzed archive size.
The downloaded label archive matches its official MD5, and five representative
local labels were byte-compared successfully. A full per-file byte comparison
was not completed; this is not a raw-to-feature reproduction claim.

Redistributed numeric features preserve the licensed source's attribution.
No camera imagery, faces, plates or raw camera frames are included. The license
does not warrant that all other rights apply to every possible use of the raw
imagery; obtain additional permissions where necessary.

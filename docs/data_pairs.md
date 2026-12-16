# Source imagery and pairing

The benchmark uses paired NAIP imagery and canopy height models (CHMs). The [upstream dataset guide](source_dataset.md) describes the source collection. Its partitions refer to the upstream dataset. VertiCue-Bench uses a main benchmark in southern California and a separate evaluation in the Central Corn Belt Plains.

Use the [source catalogue](metadata/files.csv), [main source references](metadata/main_source_references.csv) and [independent source index](metadata/epa54_source_index.csv) to identify the corresponding source pairs. The main set contains 1,517 questions from 1,268 source pairs. The independent set contains 126 questions from 120 pairs. Several questions may use one source pair.

### Spatial alignment

Use the CHM grid as the spatial reference. Map the NAIP bands and their validity mask onto that grid. Retain NIR when spectral masks require it. Read the CHM scale and validity information and convert valid heights to meters. Keep the original source identity and crop offsets when generating question views.

### Access

See the [repository guide](../README.md) for evaluation assets. For regeneration from source imagery, use the [construction guide](construction.md) and keep the source directories `chm/` and `naip/` under the configured source root. The numerical raster is required for measurement. A colorized preview alone cannot reproduce the reference measurements.

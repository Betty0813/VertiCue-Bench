# Benchmark construction

## Task Generation

1. Use the [source-pair catalogue](metadata/files.csv) and
   [source dataset guide](source_dataset.md) to locate the NAIP and CHM
   granules. CHM storage values are converted to meters and invalid pixels are
   excluded. [gt_l5_build.py](../scripts/gt_l5_build.py) contains
   `read_chm_meters` and `read_naip_rgbn_mask_warp_to_chm` for aligning
   NAIP bands and the validity mask to the CHM grid.
2. The task builders sample marked points, boxes, or circular regions, apply
   the task-specific filters, compute the reference answer, and render the
   views. The [task table](../README.md#task-generation) maps all 17
   abbreviations to the `build_l*_*` functions in
   [L1](../scripts/gt_l1_build.py), [L2](../scripts/gt_l2_build.py),
   [L3](../scripts/gt_l3_build.py), [L4](../scripts/gt_l4_build.py), and
   [L5](../scripts/gt_l5_build.py). Their detailed rules are in the five
   `level_*_ground_truth.md` documents.
3. [build_wildbench_qa.py](../scripts/build_wildbench_qa.py) combines the
   released GT and images in `data/VertiCueBench/` with the English
   [question templates](../configs/wildbench_qa_templates.json) to produce
   per-task QA JSONL. [gt_multi_image.py](../scripts/gt_multi_image.py) renders
   the separate RGB and CHM views.

### Released references and candidate generation

Run this check from the repository root after downloading the spatial references.

```bash
python scripts/verify_final_gt.py --output outputs/verified_l5.csv
```

The [verifier](../scripts/verify_final_gt.py) joins the released GT to the
[reviewed attributes](metadata/reviewed_l5_candidates.csv) by question and
candidate ID. It applies the [L5 decision rules](level_5_ground_truth.md)
to 818 candidates and checks the 271 resulting answers against the released
labels. This tests decisions given the reviewed measurements. It does not
repeat the human annotation or remeasure pixels.

Use the top-level `gt` in the released records for scoring. Nested
`evidence_gt` fields describe the initial construction. The review changed
the class, masked height or water fraction of 102 candidates across 87
retained questions. Reviewed water fractions leave multiple eligible sites
for `l5_3_3`, `l5_3_7`, `l5_3_64` and `l5_3_85`. The best eligible site
remains B for the first question and changes to A, C and C for the other
three, respectively. The historical `stability.best` field can therefore
differ from the final reference. The OSP sampler stores a constant
`win_rate_best`. Use the recomputed scores and the margin between the two
best eligible sites when at least two are available.

To generate new candidates, point `src` to the source rasters described in
[Source imagery](source_dataset.md). The following commands write to a
separate directory. The main release reflects subsequent filtering and
annotation review, so resampling alone cannot recreate the published split.

```bash
src="${VERTICUE_SOURCE_ROOT:-data}"
for level in 1 2 3 4 5; do
  python "scripts/gt_l${level}_build.py" --data "$src" --out_root "outputs/candidates/gt_l${level}"
done
```

To render English questions from the **released** spatial references, use
the command below. The template sampler can select different wording.
Use the published `eval/eval_data/` files for the evaluation prompts.

```bash
python scripts/build_wildbench_qa.py --data_root data --lang en --output_mode multiple --out outputs/rebuilt_main_qa
```

[dataset_construction/run.py](../scripts/dataset_construction/run.py) uses
[dataset_build.yaml](../configs/dataset_build.yaml) for source and candidate
selection. [external_test_construction/](../scripts/external_test_construction/)
contains the independent-test staging and assembly code. The
[independent-test configuration](../configs/external_v2.yaml) sets the
17 task quotas and answer slots. The [source inventory](../scripts/dataset_construction/source_inventory.py)
links the released QA to spatial GT and source pairs. To check that the
Raw and Oracle QA match the corresponding GT records, run
`python scripts/dataset_construction/source_inventory.py`. The
released [reviewed L5 records](metadata/reviewed_l5_candidates.csv) provide
final land-cover labels, mask-based mean heights, and water fractions.

### Independent test construction

Use the released external QA and spatial GT to reproduce the reported test
inputs. To build an independent set from source imagery, first download
and extract the UTM 16 groups in the [source guide](source_dataset.md).
The source root must contain both `chm/` and `naip/`.

```bash
python scripts/dataset_construction/sources.py --region epa54 --source-root "${VERTICUE_SOURCE_ROOT:-data}"
python scripts/dataset_construction/run.py --stage external --region epa54
python scripts/external_test_construction/stage.py
python scripts/external_test_construction/assemble.py --pack
```

The seed and candidate pools are created under `outputs/dataset_builds/`.
The assembly step selects the task and answer quotas from
[`external_v2.yaml`](../configs/external_v2.yaml). If a quota is unfilled,
generate another candidate round with `stage.py --round 2` and rerun
assembly. Use the published sample IDs for the paper's evaluation.

### Counterfactual construction

The [L1 builders](../scripts/gt_l1_build.py) and [L5 height
editors](../scripts/dataset_construction/l5.py) implement the numerical
interventions. The L5 editors use vegetation-shaped supports with
parameters in [`counterfactual_natural_v5.yaml`](../configs/counterfactual_natural_v5.yaml).
The release organizes
both levels by Baseline, Flip, and Placebo. The
[triplet manifest](metadata/counterfactual_triplets.csv) relates the versions
to their question IDs. [The source-pair manifest](metadata/counterfactual_source_pairs.csv)
provides the L1 raster provenance. The L5 GT indexes provide the source
raster and candidate references for each variant. Evaluation assets and the edited numerical CHM
and mask files are under `data/counterfactual/assets/`.

Validate the released question IDs and GT with `source_inventory.py`. Use
the same Oracle generator as for the main benchmark to regenerate
measurements for the released variants. Set `VERTICUE_SOURCE_ROOT` for
the original CHM and NAIP rasters if they are stored outside `data/`.

```bash
python scripts/dataset_construction/source_inventory.py
python scripts/oracle_generation/generate_oracle.py \
  --input-dir eval/eval_data/counterfactual/L5/flip \
  --gt-index data/counterfactual/tool_assets/L5/flip/gt_index.jsonl \
  --output-dir outputs/rebuilt_oracle/L5/flip
```

Use the corresponding level and variant in all three paths for another
counterfactual condition.

## Threshold Selection

Use the frozen [L5 configuration](../configs/l5_config.jsonl) with the
corresponding GT builders. [analyze_bins_and_thresholds.py](../scripts/analyze_bins_and_thresholds.py)
inspects point and regional-height distributions. [calibrate_l5_params.py](../scripts/calibrate_l5_params.py)
computes the L5 parameters from the source-pair index and aligned rasters.

| Parameter group | Selection rule and use |
|---|---|
| SGF | `L5_1` stores height intervals, inner and outer margins, and the RGB similarity filter. The code computes mean heights over pixels selected by the task's class-specific measurement mask. |
| L4 cross-modal matching | The `L5_2` section supplies the valid-coverage filters, alignment scales, and matching-score margins used by the L4 builder. |
| CMD | `L5_3` stores class-dependent height ranges, sampling thresholds, upper and lower canopy fractions, and the image-pair similarity threshold. |
| OSP | `L5_4` stores the disk and ring sizes, water filters, and scoring weights. The open and shelter heights are the 20th and 80th percentiles of valid chip mean heights, respectively. Their released values are 0.692 m and 4.186 m. |

The vegetation measurement mask uses NDVI `(NIR - red) / (NIR + red)`
with the configured vegetation threshold, 0.20 in the main SGF and CMD
builders. The SGF water measurement mask uses
NDWI `(green - NIR) / (green + NIR)`, NDVI, and normalized NIR
thresholds together. OSP uses the NDWI and NIR thresholds stored in the
`water` section of the frozen configuration. In every case, the score uses
valid raster values within the designated measurement support.

For the released benchmark, use the active task blocks in
[the frozen configuration](../configs/l5_config.jsonl). SGF, CMD and OSP
read L5_1, L5_3 and L5_4, respectively. The calibration diagnostics
include earlier settings. In particular, the released OSP task uses
a 30-pixel interior radius, outer radii from 60 to 85 pixels and a
minimum score margin of 0.25 when at least two candidates are eligible.
The stored P_win value of 0.60 is not an empirical win-rate check in
the legacy OSP builder.

The command below explores recalibration on a selected set of source images.
Its default parameters can differ from the released settings.
Write the results to a separate file to preserve the frozen configuration.

```bash
python scripts/calibrate_l5_params.py \
  --data_root "$VERTICUE_SOURCE_ROOT" --files_csv docs/metadata/files.csv \
  --output outputs/recalibrated_l5.jsonl
```

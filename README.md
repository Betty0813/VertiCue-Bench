<h1 align="center">Exploiting the potential of vertical structure for remote sensing natural scene understanding with multimodal large language models</h1>

<p align="center">
  Jing Huang<sup>a,1</sup>, Duanchu Wang<sup>a,1</sup>, Junjie Yang<sup>b</sup>, Zihang Cheng<sup>a</sup>,<br>
  Cheng Li<sup>a</sup>, Lin Cui<sup>a</sup>, Zhouyi Wu<sup>a</sup>, Di Wang<sup>a,c,*</sup>
</p>

<p align="center">
  <sup>a</sup> School of Software Engineering, Xi’an Jiaotong University, Xi’an, 710049, China<br>
  <sup>b</sup> Shenyang Institute of Automation, University of Chinese Academy of Sciences, Shenyang, 110169, China<br>
  <sup>c</sup> State Key Laboratory of Human-Machine Hybrid Augmented Intelligence, Xi’an Jiaotong University, Xi’an, 710049, China
</p>

<p align="center">
  <sup>1</sup> These authors contributed equally. <sup>*</sup> Corresponding author.
</p>

## Overview

VertiCue-Bench evaluates whether multimodal models can perceive, locate, and use
canopy height evidence in remote-sensing images. The benchmark covers 17 tasks
across five levels, from point-wise height reading to joint semantic and geometric decisions.

![VertiCue-Bench task taxonomy and examples for all 17 tasks](docs/figures/fig1_framework.png)

## Installation

Use Python 3.10 or later. From the repository root, create an environment and
install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eval/evaluate.py --help
```

## Data

### Download and extraction

Download the benchmark assets from [VertiCue-Bench on Hugging Face](https://huggingface.co/datasets/Jing813/VertiCue-Bench).
The dataset is available as a directory tree. Run these commands from the
repository root to download it.

```bash
python -m pip install huggingface_hub
hf download Jing813/VertiCue-Bench --repo-type dataset "--include=data/**" --local-dir .
```

If you download the assets separately, place the four dataset folders
directly under `data/` next to `eval/` at the repository root.

Dataset names match between `eval/eval_data/` and `data/`.
The former holds per-task `QA_*.jsonl` files. Every QA record provides the
question, reference answer, and paths to its evaluation views.

| Dataset directory | QA | Assets and spatial references |
|---|---|---|
| `VertiCueBench/` | `raw/`, `oracle/`, `rgb_only/`. Main QA covers 1,517 questions and 17 tasks. | Aligned evaluation views, final task GT, ROI and candidate records. |
| `external/` | `qa/`, `oracle/`, `conditions/`. The independent set covers 126 questions. | Per-question evaluation views, the Tool GT index, and dataset manifests. |
| `counterfactual/` | L1 and L5, each with `baseline/`, `flip/`, and `placebo/`, with matching Oracle QA. | 132 L1 and 90 L5 triplets, evaluation views, GT indexes, numeric CHM edits, and masks. |
| `Variant_Robustness/` | Alternate presentation QA for the 487 matched questions. | Presentation views and their question ID map. |

[Metadata](docs/metadata/) includes the source-pair lists, triplet manifest,
question-ID mappings, and reviewed L5 candidate records.
The [main source map](docs/metadata/main_source_references.csv) identifies
1,268 distinct source image pairs.

### Source imagery

Get the original GeoTIFFs from the [CHM–NAIP archive](https://rangeland.ntsg.umt.edu/data/rap/chm-naip/).
Download the CHM and NAIP TAR for each group below. Extract or arrange each
GeoTIFF at the path listed in the [source indexes](docs/metadata/).

| Use | UTM groups | Archive directories |
|---|---|---|
| UTM zone 10 | 10-381, 10-382, 10-383 | [CHM](https://rangeland.ntsg.umt.edu/data/rap/chm-naip/chm/10/), [NAIP](https://rangeland.ntsg.umt.edu/data/rap/chm-naip/naip/10/) |
| UTM zone 16 | 16-458, 16-459 | [CHM](https://rangeland.ntsg.umt.edu/data/rap/chm-naip/chm/16/), [NAIP](https://rangeland.ntsg.umt.edu/data/rap/chm-naip/naip/16/) |

The first pair of archives is `chm/10/10-381.tar` and `naip/10/10-381.tar`.
Set `VERTICUE_SOURCE_ROOT` to the directory containing the extracted `chm/` and
`naip/` trees. The default is `data/`. See the
[source documentation](docs/source_dataset.md) for details.

## Prompts

The shared Raw and Tool-once system text is in
[eval/prompts.py](eval/prompts.py). The CoT prompts are in
[eval/cot_protocol.py](eval/cot_protocol.py). The
[Prompts](docs/evaluation.md#prompts) guide links each condition to its
system text, task inputs, tool schema, or Oracle evidence. It also links
the SP-CHM and PGU-Check workflows and the native-model prompt sources.

## Verify the main L5 references

After installing the data, run `python scripts/verify_final_gt.py --output outputs/verified_l5.csv`.
This checks the decisions for 100 SGF, 95 CMD and 76 OSP questions against the released references.
See the [construction guide](docs/construction.md#released-references-and-candidate-generation) for the spatial measurements and reviewed labels.

## Evaluation

Start the model service or configure the API for the chosen backend. Set the
variables for that backend using your own credentials and endpoint.

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
export OPENAI_BASE_URL="https://your-api-endpoint.example/v1"
export AIHUBMIX_API_KEY="YOUR_API_KEY"
export AIHUBMIX_BASE_URL="https://your-api-endpoint.example/v1"
export LOCAL_API_KEY="YOUR_LOCAL_API_KEY"
export LOCAL_BASE_URL="https://your-model-endpoint.example/v1"
```

Run one Raw question through a local model service.

```bash
python eval/evaluate.py --backend local --mode raw --input "$PWD/eval/eval_data/VertiCueBench/raw" \
  --model Qwen/Qwen3.5-9B --image_field previews \
  --num_samples 1 --workers 1 --output "$PWD/outputs/raw"
```

Omit `--num_samples 1` for a complete run. The example writes records below
`outputs/raw/Qwen/Qwen3.5-9B/`. Use a different output root for each
condition, such as `outputs/tool` and `outputs/oracle`. Keep all records
from the same run together. The [analysis guide](docs/evaluation.md#statistical-analysis)
explains final scoring, source-scene uncertainty, L5 errors and regional results.

Use the same entry with `--mode oracle` and `eval/eval_data/VertiCueBench/oracle/`, or
`--mode rgb-only` and `eval/eval_data/VertiCueBench/rgb_only/`. Use `--mode tool` for one CHM
query. For external Tool, pass `--gt-index data/external/tool_assets/gt_index.jsonl`.

See [evaluation settings](docs/evaluation.md) for model adapters, prompts,
additional experiments, and statistics commands.

## Task Generation

The task abbreviations follow Table 3 of the paper and are listed in task ID order.

| Tasks | Task abbreviations | Generation functions |
|---|---|---|
| L1-1–L1-4 | HC, HT, RHR, HDC | `scripts/gt_l1_build.py`, `build_l1_1` through `build_l1_4` |
| L2-1–L2-4 | CT, TCE, PL, STC | `scripts/gt_l2_build.py`, `build_l2_1` through `build_l2_4` |
| L3-1–L3-3 | DSL, TD, GSD | `scripts/gt_l3_build.py`, `build_l3_1` through `build_l3_3` |
| L4-1–L4-3 | RGM, CGM, CC | `scripts/gt_l4_build.py`, `build_l4_1` through `build_l4_3` |
| L5-1–L5-3 | SGF, CMD, OSP | `scripts/gt_l5_build.py`, `build_l5_1` through `build_l5_3` |

The builders sample candidates and compute reference answers from aligned
CHM–NAIP pairs. [`scripts/build_wildbench_qa.py`](scripts/build_wildbench_qa.py)
uses the [question templates](configs/wildbench_qa_templates.json) to turn task
GT into QA. Threshold selection is implemented in `scripts/analyze_bins_and_thresholds.py`
and `scripts/calibrate_l5_params.py`. The
[fixed L5 parameters](configs/l5_config.jsonl) document the construction rules.
Use the released question IDs and reference records for exact evaluation.
The [construction guide](docs/construction.md) distinguishes the released
records from newly sampled candidates.

![Data preprocessing, ground-truth construction, and quality control](docs/figures/fig2_pipeline.png)

### Threshold Selection

See [Threshold Selection](docs/construction.md#threshold-selection) for the measured pixels, calibration, and frozen parameters.

### Oracle

The [CHM tools](docs/tool_reference.md) in `eval/chm_tool.py` expose Point, Box,
and Circle. L1 uses Point, L5-3 uses Circle, and the other tasks use Box. The model
can issue one tool call. Coordinates are zero-based `(column, row)` within the
requested subimage, with the origin at top left. Box endpoints are inclusive at
the top-left and exclusive at the bottom-right. Distances are in pixels and
heights in meters.

[`generate_oracle.py`](scripts/oracle_generation/generate_oracle.py) measures at
reference locations using the same tools and adds `oracle_prompt` to each QA
record. The evaluator appends this physical evidence to the question. To
generate the main Oracle QA, run the following command.

```bash
python scripts/oracle_generation/generate_oracle.py \
  --input-dir eval/eval_data/VertiCueBench/raw --output-dir outputs/oracle_qa
```

Use `--gt-index` with the corresponding external or counterfactual Tool index for
the other datasets. Counterfactual variants use their own numeric CHM assets.

## Code

| Topic | Implementation and instructions |
|---|---|
| Task Generation | [Task Generation](docs/construction.md#task-generation) |
| Threshold Selection | [Threshold Selection](docs/construction.md#threshold-selection) |
| Tool Interfaces | [Tool Interfaces](docs/tool_reference.md#tool-interfaces) |
| Coordinate Conventions | [Coordinate Conventions](docs/tool_reference.md#coordinate-conventions) |
| Model Inference Settings | [Model Inference Settings](docs/evaluation.md#model-inference-settings) |
| Experiment entry points and analysis | [Code](docs/evaluation.md#code) and [Statistical Analysis](docs/evaluation.md#statistical-analysis) |

`configs/` holds task parameters and build configurations, `eval/` holds
the evaluation entry point and prompt sources, and `scripts/` holds
construction, experiment, and analysis code.

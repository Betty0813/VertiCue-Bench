# Evaluation and analysis

## Prompts

Each `QA_*.jsonl` record supplies its own `question`. The evaluator assembles
that text and the selected images with the system prompt for the condition.
The links below point to the prompt sources used by the code.

| Condition | System prompt and input |
|---|---|
| Raw and RGB-only | `RAW_PROMPT` in [eval/prompts.py](../eval/prompts.py). RGB-only selects the RGB view for the applicable tasks. |
| Tool-once | `TOOL_PROMPT` in [eval/prompts.py](../eval/prompts.py), plus the task-specific function schema from [eval/utils.py](../eval/utils.py) and [eval/tool_schema.py](../eval/tool_schema.py). |
| Oracle | `RAW_PROMPT` and the individual QA record's `oracle_prompt`. The measurements are produced by [generate_oracle.py](../scripts/oracle_generation/generate_oracle.py). |
| Generic CoT and height-cue CoT | `GENERIC_COT_PROMPT` and `HC_COT_PROMPT` in [eval/cot_protocol.py](../eval/cot_protocol.py). Select `--prompt generic_cot` or `--prompt hc_cot`. |
| SP-CHM and PGU-Check | [SP-CHM workflow](../scripts/programmatic_baselines/prompts/sp_chm.md) and [PGU-Check workflow](../scripts/programmatic_baselines/prompts/pgu_check.md). [framework.py](../scripts/programmatic_baselines/framework.py) combines the selected workflow with SpatialClaw's response and answer-format sections. |
| RemoteReasoner and RSThinker | `SYSTEM_PROMPT` in [native_remotereasoner.py](../eval/native_remotereasoner.py) and [native_rsthinker.py](../eval/native_rsthinker.py), respectively. |

## Model Inference Settings

Use [evaluate.py](../eval/evaluate.py) with `--backend`, `--model`, and
`--transport`. Supply your own API configuration or start a local model
service with the selected served-model name. The entry point defaults to
temperature 0, Chat transport, and the `previews` image field. Override the
generation limit with `--max-tokens` where the backend supports it.

| Model | Settings and adapters |
|---|---|
| GPT-5 | API backend, `--reasoning-effort low`. Use Responses for Raw and Oracle and Chat for Tool-once. |
| GPT-5-mini | API backend, `--reasoning-effort high`. Use Responses for Raw and Oracle and Chat for Tool-once. |
| Gemini-3-Flash | API backend, `--model gemini-3-flash-preview`. The evaluator selects the Gemini adapter for Tool-once. |
| Qwen3.5-9B | Local backend. Use the vLLM `qwen3_coder` parser for Tool. The evaluation serving context was 262,144 tokens. |
| Qwen3.5-27B | Local backend and `qwen3_coder` for Tool. The evaluation serving context was 131,072 tokens. The evaluator selects the large-model Tool adapter. |
| InternVL3.5-8B | Local backend, Hermes parser and [InternVL Tool template](../eval/internvl_tool_once_v2.jinja). Provide the tokenizer directory with `--model-path`. |
| InternVL3.5-14B | Local backend, Hermes parser and the same InternVL Tool template. Provide the tokenizer directory with `--model-path`. |
| Mistral-Small-3.2-24B | Local backend, native Mistral server format and the Mistral Tool parser. Provide the tokenizer directory with `--model-path`. |
| Gemma-3-12B | Local backend for direct visual evaluation. |
| RemoteReasoner | `--backend remotereasoner --model-path CHECKPOINT`, with the model's ms-swift environment. |
| RSThinker | `--backend rsthinker --model-path CHECKPOINT`, with the model's Transformers environment. |

For Tool-once use `--mode tool --transport chat`. Local Tool adapters can
also read the tokenizer directory from `LOCAL_TOKENIZER_DIR`.
For a local visual run, set `LOCAL_BASE_URL` and `LOCAL_API_KEY` for the server.

Gemini Tool-once uses the compatible Chat endpoint for the tool request and
the Gemini native endpoint for the final answer. By default, the native API
base is `/gemini/v1beta` on the Chat gateway. Set `GEMINI_NATIVE_BASE_URL`
to override this base. If the native API uses a separate host, provide its
credential in `GEMINI_NATIVE_API_KEY`. The native final request disables
function calling.

## Code

From the repository root, the evaluator can validate input paths and load
one question without sending a model request.

```bash
python eval/evaluate.py --dry-run --num-samples 1
```

| Condition | Entry point and inputs |
|---|---|
| Main Raw | `--mode raw --input eval/eval_data/VertiCueBench/raw` |
| Main Tool-once | `--mode tool --input eval/eval_data/VertiCueBench/raw`. The main spatial registry reads GT below `data/VertiCueBench`. |
| Main Oracle | `--mode oracle --input eval/eval_data/VertiCueBench/oracle` |
| Main RGB-only | `--mode rgb-only --input eval/eval_data/VertiCueBench/rgb_only` |
| Independent test | Use `eval/eval_data/external/qa` for Raw and Tool and `eval/eval_data/external/oracle` for Oracle. For Tool, pass `--gt-index data/external/tool_assets/gt_index.jsonl`. Presentation and RGB-only inputs are under `eval/eval_data/external/conditions/`. |
| Counterfactual | Use a level and variant, for example `eval/eval_data/counterfactual/L5/flip` for Raw or `eval/eval_data/counterfactual/oracle/L5/flip` for Oracle. The corresponding GT index is `data/counterfactual/tool_assets/L5/flip/gt_index.jsonl`. L1 uses the same directory pattern. |
| Presentation robustness | Use `eval/eval_data/Variant_Robustness` with `--image-field previews`, `multi_image`, `viridis`, `gray`, `turbo`, `legend2` or `legend3_1`. Use `--image-first` for image-first inputs. The paired analysis uses 487 questions. |
| CoT | Use the Raw entry point with `--prompt generic_cot` or `--prompt hc_cot` and the model's backend. |

Use a separate `--output` for each condition and counterfactual variant.
The evaluator records predictions and provisional scores. [eval/utils.py](../eval/utils.py)
implements rule matching and an optional judge fallback. The evaluation entry
point defaults to o3-mini for judging. Set JUDGE_BASE_URL and JUDGE_API_KEY
when using a separate endpoint. [merge_eval_results.py](../eval/merge_eval_results.py)
writes the prediction records to JSONL and the provisional summary to a separate `.summary.txt` file.

For the main comparisons in the paper, use the final scoring and aggregation
in [statistical_analysis/run.py](../scripts/statistical_analysis/run.py).
A single-choice response must identify one final option. A ranking requires
the exact complete order. Ambiguous answers are incorrect. For paired
comparisons, inspect the matched question count and the final unified_correct
field in the per-question records.

### Repeated inference and option order

Set `VERTICUE_REFERENCE_RESULTS` to the merged reference Raw answers and
choose an output directory. [prepare.py](../scripts/repetition_and_option_order/prepare.py)
creates the repeated and permuted inputs. [infer.py](../scripts/repetition_and_option_order/infer.py)
runs a specified condition through the main evaluator. [report.py](../scripts/repetition_and_option_order/report.py)
summarizes the results. Start the local model service, set `LOCAL_BASE_URL`
and use `infer.py --help` to list the repeated-run and order-perturbation names.

For the default Qwen3.5-9B run, place the checkpoint under `Open_model/Qwen3.5-9B`.
Use a complete 1,517-question Raw reference and retain the same model files and evaluation code throughout.

```bash
python eval/merge_eval_results.py --result_root outputs/raw/Qwen/Qwen3.5-9B --input_dir eval/eval_data/VertiCueBench/raw --output_jsonl outputs/raw/reference.jsonl
export VERTICUE_REFERENCE_RESULTS="$PWD/outputs/raw/reference.jsonl"
python scripts/repetition_and_option_order/prepare.py
for run in run_repeat_1 run_repeat_2 run_shuffle_1 run_shuffle_2; do
  python scripts/repetition_and_option_order/infer.py "$run"
done
python scripts/repetition_and_option_order/report.py
```

The first permutation covers all 1,337 eligible questions. The second
covers the 1,056 questions with three or four options. The 281 two-option
questions have only one possible swap. Compare the selected content after
undoing the permutation.

### Programmatic methods

Run the programmatic methods on Linux. The runner uses `fcntl` for file
locking. Install Bubblewrap (`bwrap`) and use a separate Python environment for
the programmatic runner. Its NumPy constraint differs from the main environment. Install [the method dependencies](../scripts/programmatic_baselines/requirements.txt)
and set `SPATIALCLAW_ROOT` to a checkout of [SpatialClaw](https://github.com/NVlabs/SpatialClaw)
at commit `486b1b9925aea737de7e426fcad9af276cad2e14`. The
[version record](../scripts/programmatic_baselines/configs/spatialclaw_source.json)
includes the archive checksum. Start a local vLLM service for `Qwen/Qwen3.5-9B`
with the chat render endpoint and set `AE4_PORT` if using a port other than
18124. The shared configuration uses temperature 0, presence penalty 1.5,
and a 32,768-token generation limit. The workflow permits one step for SP-CHM
and five for PGU-Check.

```bash
python -m venv .venv-programs
source .venv-programs/bin/activate
python -m pip install -r scripts/programmatic_baselines/requirements.txt
python scripts/programmatic_baselines/run.py --scope smoke --method sp_chm
python scripts/programmatic_baselines/run.py --scope smoke --method pgu_check
```

Use --scope full for both methods to evaluate all 1,517 questions across the 17 tasks.
The shared settings are in [common.json](../scripts/programmatic_baselines/configs/common.json).
For [report.py](../scripts/programmatic_baselines/report.py), first run the statistical
analysis below with the matching Qwen3.5-9B Raw and Tool predictions. The Tool run
must use the task-specific single-call protocol and identify it as tool_once_task_geometry.
Run the following from the repository root. Incomplete runs produce completion counts only.

~~~bash
python scripts/programmatic_baselines/run.py --scope full --method sp_chm
python scripts/programmatic_baselines/run.py --scope full --method pgu_check
python scripts/programmatic_baselines/report.py --reference-dir outputs/statistical_analysis/main_comparison
~~~

If AE4_RUN_ID was set, also pass --run-root outputs/programmatic_baselines/full/RUN_ID
with the actual run identifier. Report the item_micro values for comparison with Table 13.

## Statistical Analysis

The [example configuration](../configs/statistical_analysis_example.json)
computes Raw, Tool, and Oracle summaries and paired comparisons. Copy it
to a working directory and set each `runs[].path` to a prediction
directory generated by the evaluator or a merged JSONL file. Set
`runs[].model` and `families[].models` to the same analysis label. The
`groups` list selects level and overall comparisons (`main`) and
individual tasks (`leaf`).


The example tests one model. To reproduce the Holm adjustments in Table 10,
supply all relevant prediction runs and list every comparable model in each
comparison family. Include eight models for Tool vs Raw and Oracle vs Tool,
and eleven for Oracle vs Raw. The main family for each comparison contains
L1 through L5, L1–L4 combined and Overall, yielding 56, 56 and 77 tests.
Leaf-task tests are adjusted separately. The reported difference is b minus a.

```bash
mkdir -p outputs/statistical_analysis
cp configs/statistical_analysis_example.json outputs/statistical_analysis/run_config.json
python scripts/statistical_analysis/run.py \
  --config outputs/statistical_analysis/run_config.json --version main_comparison
```

This writes `aggregate_metrics.csv`, `task_metrics.csv` and
`paired_comparisons.csv` under `outputs/statistical_analysis/main_comparison/`.
Use a distinct version name for a separate analysis.

### Coverage and paired comparisons

Use one run per model and condition. The model label joins a run to a
comparison family. Set `protocol` to `tool_once_task_geometry` only for
the single-query Tool setting. A merged result must retain question ID,
task, reference and the original response in `prediction` or `raw`.
The [merger](../eval/merge_eval_results.py) also saves tool calls and
execution errors. Its online scores are provisional.

The [offline scorer](../scripts/statistical_analysis/run.py) counts an
ambiguous answer as incorrect. A missing record, an infrastructure failure
or an empty response without a confirmed submission is excluded from the
scored count. If a completed submission has no final answer, list its ID
in that run's `empty_as_wrong` array after checking the record. In the
reported Qwen3.5-27B Tool run, this applied to `l3_3_82`. Check the actual
status in new runs. Inspect `n_expected`, `n`, `n_excluded` and the matched
pair counts before comparing results.

For Tables 10 and C.1, use `Overall` and `item_micro` in the aggregate
metrics. The `normalized` column is CAA. Paired differences use the
common scored questions and are reported as fractions. Multiply accuracy
differences by 100 for percentage points. The [statistical functions](../scripts/statistical_analysis/core.py)
group questions linked by shared source CHM chips into 783 clusters,
resample clusters together and retain the task weights. With seed
`20261122`, 9,530 of 10,000 draws cover all 17 tasks for the complete set.
The paired tests use two-sided McNemar tests and Holm adjustment within
each configured family.

### L5 error analysis

For Figure 11 and Table 9, save a manifest such as the following in
`outputs/l5_runs.json`. Add the other Raw model runs for a full comparison.
Each path contains per-task folders with one JSON record per prediction.

```json
{"runs": [{"model": "Qwen3.5-9B", "condition": "Raw", "path": "outputs/raw/Qwen/Qwen3.5-9B"}]}
```

```bash
python scripts/l5_error_analysis/audit.py --runs-config outputs/l5_runs.json --output outputs/l5_analysis
```

`outcome_counts.csv` uses all 271 L5 questions per model. An invalid or
missing answer counts as Both Wrong. The opportunity adjustment in
`candidate_opportunity.csv` uses only uniquely identified final choices
and a uniform draw over all options for each question. Multiply the
adjusted gap and interval limits by 100 for percentage points.
`geometric_deviation.csv` excludes reference choices when grouping
verified geometric violations. Lower means strictly below the subtask
median. Higher includes the median. The L5 rows average the subtask
observed-to-expected ratios with weights proportional to the number of
analyzed questions.

### Regional comparisons

```bash
python scripts/regional_analysis/run.py --reference-dir outputs/statistical_analysis/main_comparison --version main_regions
```

The [regional analysis](../scripts/regional_analysis/run.py) checks the
question IDs, targets, scene groups and score totals. See
`outputs/regional_analysis/main_regions/regional_medians.csv` for the
Table 14 summaries. Each group uses the same set of models with Raw, Tool
and Oracle estimates for every group. The paper uses eight such models.
The report lists the models actually present. For the alternative
weighting, compare the Overall `estimate` and `equal` fields in
`micro_vs_equal_land_cover.csv`.

### Presentation, external and counterfactual comparisons

For Table 8, use `eval/eval_data/Variant_Robustness` for **every** run,
including the canonical baseline. Use `previews` for Canonical, the same
field with `--image-first` for image-first, and `multi_image` for Separate
(RGB first, then CHM). The colormap fields are `viridis`, `gray` and
`turbo`. Use `legend2` for the missing colorbar and `legend3_1` for the
incorrect colorbar. The [mapping](metadata/presentation_pairs.csv) links
487 variant IDs to the main references. All answers match, but the wording
differs for 442 pairs. Keep the variant question fixed across layouts.

For these comparisons, use the statistical configuration above with
condition names `Canonical`, `image_first`, `Separate`, `viridis`, `gray`,
`turbo`, `legend2` and `legend3_1`. Specify each run's own output path.
Use `"families": []` for condition summaries alone.

For the independent test and counterfactual experiments, use the
[experiment scorer](../scripts/experiment_scoring/score_revision_runs.py).
Example manifest for `outputs/other_runs.json` after merging predictions:

```json
{"runs": [{"dataset": "external", "condition": "raw", "model": "Qwen3.5-9B", "predictions": ["outputs/external/raw.jsonl"]}]}
```

```bash
python scripts/experiment_scoring/score_revision_runs.py --runs-config outputs/other_runs.json
```

For Figure 13, use paired `raw` and `rgb_only` runs of each model.
`external_rgb_pairs.csv` reports correct counts for the same L1–L3 and L5
questions. For Table 17 use conditions such as `variants/separate` with
the corresponding input folder in `eval/eval_data/external/conditions/`.

For counterfactual transitions, use `"dataset": "counterfactual"`, level
`L1` or `L5` and condition `raw` or `oracle`. Supply separate runs with
`variant` set to `baseline`, `flip` and `placebo` for the same model.
This scorer keeps the entire specified question set in the denominator.

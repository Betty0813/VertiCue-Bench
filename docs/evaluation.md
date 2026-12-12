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
The evaluator writes per-question predictions and scores. [eval/utils.py](../eval/utils.py)
implements answer extraction, rule-based matching, and the judge fallback.
The evaluator's default judge model is `o3-mini`. Use
[merge_eval_results.py](../eval/merge_eval_results.py) for merged outputs.
Set `JUDGE_BASE_URL` and `JUDGE_API_KEY` when the judge uses a separate
endpoint.

### Repeated inference and option order

Set `VERTICUE_REFERENCE_RESULTS` to the merged reference Raw answers and
choose an output directory. [prepare.py](../scripts/repetition_and_option_order/prepare.py)
creates the repeated and permuted inputs. [infer.py](../scripts/repetition_and_option_order/infer.py)
runs a specified condition through the main evaluator. [report.py](../scripts/repetition_and_option_order/report.py)
summarizes the results. Start the local model service, set `LOCAL_BASE_URL`
and use `infer.py --help` to list the repeated-run and order-perturbation names.

### Programmatic methods

Run the programmatic methods on Linux. The runner uses `fcntl` for file
locking. Install [the method dependencies](../scripts/programmatic_baselines/requirements.txt)
and set `SPATIALCLAW_ROOT` to a checkout of [SpatialClaw](https://github.com/NVlabs/SpatialClaw)
at commit `486b1b9925aea737de7e426fcad9af276cad2e14`. The
[version record](../scripts/programmatic_baselines/configs/spatialclaw_source.json)
includes the archive checksum. Start a local vLLM service for `Qwen/Qwen3.5-9B`
with the chat render endpoint and set `AE4_PORT` if using a port other than
18124. The shared configuration uses temperature 0, presence penalty 1.5,
and a 32,768-token generation limit. The workflow permits one step for SP-CHM
and five for PGU-Check.

```bash
python -m pip install -r scripts/programmatic_baselines/requirements.txt
python scripts/programmatic_baselines/run.py --scope smoke --method sp_chm
python scripts/programmatic_baselines/run.py --scope smoke --method pgu_check
```

Select `--scope full` to evaluate the full main QA set. See
[common.json](../scripts/programmatic_baselines/configs/common.json) for
the shared settings and [report.py](../scripts/programmatic_baselines/report.py)
for method summaries.

## Statistical Analysis

The [example configuration](../configs/statistical_analysis_example.json)
computes Raw, Tool, and Oracle summaries and paired comparisons. Copy it
to a working directory and set each `runs[].path` to a prediction
directory generated by the evaluator or a merged JSONL file. Set
`runs[].model` and `families[].models` to the same analysis label. The
`groups` list selects level and overall comparisons (`main`) and
individual tasks (`leaf`).

```bash
mkdir -p outputs/statistical_analysis
cp configs/statistical_analysis_example.json outputs/statistical_analysis/run_config.json
python scripts/statistical_analysis/run.py \
  --config outputs/statistical_analysis/run_config.json --version main_comparison
```

This writes `aggregate_metrics.csv`, `task_metrics.csv` and
`paired_comparisons.csv` under `outputs/statistical_analysis/main_comparison/`.
Use a distinct version name for a separate analysis.

- [eval/statics_select.py](../eval/statics_select.py) summarizes accuracy from the per-model result directory.
- [statistical_analysis/run.py](../scripts/statistical_analysis/run.py) aggregates Accuracy and CAA. Its run configuration supplies `runs`, `tool`, comparison `families`, `seed`, and `bootstrap_draws`. Each run points to scores from its model and condition. Set `--config`, `--version`, and `--stage` when invoking the script.
- [statistical_analysis/core.py](../scripts/statistical_analysis/core.py) contains Wilson intervals, paired scene-cluster bootstrap, McNemar's test, and Holm adjustment. Pooled CAA uses `(number correct - sum of chance probabilities) / (N - sum of chance probabilities)`. The chance term follows the legal answer set for each item.
- [statistical_analysis/audits.py](../scripts/statistical_analysis/audits.py) joins QA to GT, pairs presentation variants and L1 counterfactual versions, and identifies shared source scenes. [experiment_scoring/score_revision_runs.py](../scripts/experiment_scoring/score_revision_runs.py) summarizes external, counterfactual, and weak-prompt runs. Use its `--runs-config` with a JSON object containing a `runs` list. Each entry supplies `dataset` (`external`, `counterfactual`, or `weak`), `model`, `condition`, and a `predictions` list of merged JSONL files. For counterfactuals also supply `level` (`L1` or `L5`) and `variant`.
- [regional_analysis/run.py](../scripts/regional_analysis/run.py) and [land_cover_accuracy_by_model.py](../scripts/land_cover_grouping/land_cover_accuracy_by_model.py) group outcomes by source metadata. [l5_error_analysis/audit.py](../scripts/l5_error_analysis/audit.py) calculates error decomposition, candidate-opportunity adjustment, and geometric deviation using [reviewed L5 candidates](metadata/reviewed_l5_candidates.csv). Pass `--runs-config` for model result directories and `--output` for the analysis directory.

# L4 · Cross-modal matching

The direction below goes from the query to the candidates. Panel keys refer to the measurement interface and may differ from the answer labels.

| ID | Query | Candidates and reference |
| --- | --- | --- |
| L4-1 RGM | A CHM pattern | Select the matching RGB region among A–D in the full image. |
| L4-2 CGM | A marked RGB region | Select the matching CHM crop among A–D. |
| L4-3 CC | A fixed RGB view | Identify the consistent CHM among the left and right panels, one of which is a swap. |

The [builder](../scripts/gt_l4_build.py) uses the registered source correspondence and task-specific checks to select candidates. Retain the mapping between the displayed panel and its source support after any shuffling. The final reference refers to the displayed order.

The [tool schema](../eval/tool_schema.py) exposes A–D for L4-1 and L4-2. L4-1 uses the full image grid and L4-2 uses the selected crop grid. L4-3 uses `left` and `right`. See the [coordinate guide](tool_reference.md) for box bounds.

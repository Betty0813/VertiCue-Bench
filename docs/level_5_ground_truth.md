## L5 Task GT Determination of rules and procedures jsonl Fields

L5 To a modeled joint reasoning and semantics—Geometrically consistent hierarchy based on CHM–NAIP Dingle data, in 2×2 Jigsaw、RGB↔CHM The generic field is the one that determines the only correct option for alignment, cognitive differentiation, camp selection, etc.：

- **Common Fields**
  - `id`：Sample unique identification (e.g., `l5_1_0`、`l5_2_0`、`l5_3_0` Wait.）。
  - `chm_path`：CHM The grid relative path (usually for the correct option) CHM Path）。
  - `naip_path`：RGB Image（NAIP）Relative Path (usually for the correct option for the sample) NAIP Path）。
  - `evidence_gt`：Evidence GT，Include details of statistics, thresholds and options that can be returned to determine。
  - `options`：List of options (keys correspond to subject position)）。
  - `gt`：Correct option keys (e.g., `"A"`/`"B"`/`"C"`/`"D"` or `"A"`/`"B"`/`"C"`）。

> Directory of Tasks Output：`scripts/gt_l5/L5-1`、`L5-2`、`L5-3`，Ham `gt_l5_<k>.jsonl`、`previews/`、`rgb/`（L5-1/L5-3 For single.；L5-2 A puzzle up and down for each sample）。L5 No output for all three tasks previews_1。

---

## L5-1 Four Gs.+Geometry（2×2 Choose one.）

- **GT Determination of rules (summary)）**
  - 4 Independent chip Spelling 2×2（A/B/C/D），Specify target semantic class per question `x ∈ {forest, shrubland, water}`。
  - For each option: semantic conditions `lc == x`，Geometric Conditions CHM Average height `mean_h` Stay within the threshold range of this category `T_range(x)` %1 %1 %1 %1 % δ_in/δ_out）。
  - **Only correct**：Just in time. 1 Options to satisfy synonyms and geometry; and to include“Syntax is wrong with geometry”and“Geometric error”Wait for more interference.。
  - Optional: correct entry with at least one jamming entry RGB Histogram cosine resemblance ≥ S_rgb，Increase 2D Dissensed.。
  - `gt` Options key to satisfy the two conditions above（`"A"`–`"D"`）。

- **jsonl Field Meaning（evidence_gt And the top floor.）**

| Field Path | Meaning |
|----------|------|
| `evidence_gt.target` | The semantic and highly-extended nature of the topic。 |
| `evidence_gt.target.x` | Objective semantic class：`"forest"` / `"shrubland"` / `"water"`。 |
| `evidence_gt.target.T_range_m` | Category CHM Allowed range of average height `[T_low, T_high]`，Unit metres。 |
| `evidence_gt.per_option` | Each option A/B/C/D Details of the decision。 |
| `per_option.*.lc` | The... ROI It’s... dominant land cover（From Sample Index）。 |
| `per_option.*.mean_h_m` | The... ROI Under a valid mimetic caliber. CHM Average height (metres)）；Vegetation class NDVI Cover me up.，water Use NDWI+Textures, etc.。 |
| `per_option.*.cond_sem` | Whether semantic conditions are met：`lc == x`。 |
| `per_option.*.cond_geo` | Whether geometry is met：`mean_h_m ∈ T_range(x)`。 |
| `per_option.*.ok` | Is it the only correct?：`cond_sem AND cond_geo`。 |
| `evidence_gt.per_option_paths` | Options correspond to chip It’s... `chm_path`、`naip_path`（Relative Path）。 |
| `options` | `[ {"key":"A","text":"upper left"}, ... ]` Corresponding 2×2 Location。 |
| `gt` | Only the correct option keys。 |

---

## L5-2 Cognitive differentiation (up and down) patch Target Type Selection）

- **GT Determination of rules (summary)）**
  - Two. patch（Go! Go!/Down），RGB Histogram cosine similarities ≥ S_rgb_pair，For manufacturing.“Similarity of appearance, different type”。
  - Target type `target ∈ {mature high-canopy forest, young forest, low-stature shrubland}`，By land_cover（forest/shrubland）+ Geometric tolerance error fraction（geo_score）Decision：
    - mature high-canopy forest：forest and is_high；
    - young forest：forest and is_low；
    - low-stature shrubland：shrubland and is_low。
  - geo_score Yes. T_range Intra-distribution sampling thresholds, statistics mean_h > t Percentage，is_high / is_low By P_HIGH / P_LOW Decision。
  - Just one. patch Match `target`，Another is clearly other; up/down random, matches target On the right side of the option。
  - Top Match → `gt="A"`，Bottom Match → `gt="B"`。

- **jsonl Field Meaning（evidence_gt And the top floor.）**

| Field Path | Meaning |
|----------|------|
| `evidence_gt.target` | Type of text to be asked on this question：`"mature high-canopy forest"` / `"low-stature shrubland"` / `"young forest"`。 |
| `evidence_gt.per_option` | Each option A/B（Up/Details of the decision。 |
| `per_option.*.land_cover` | The... patch It’s... land cover：`forest` or `shrubland`。 |
| `per_option.*.mean_h_m` | The... patch It’s... CHM Average height (metres)）。 |
| `per_option.*.geo_score` | Yes. T_range Below the internal dissipation sampling threshold mean_h > t proportion used for determination is_high/is_low。 |
| `per_option.*.is_high` | Is it a high structure?（geo_score ≥ P_HIGH）。 |
| `per_option.*.is_low` | Conviction as low structure（geo_score ≤ P_LOW）。 |
| `per_option.*.type` | The... patch Type of text determined (mature high crown forest) / young forest / low-stature shrubland）。 |
| `per_option.*.is_target` | Matching the question target（is the correct option）。 |
| `evidence_gt.rgb_hist_cosine` | Top and bottom patch It’s... RGB Histogram cosine similarities（≥ S_rgb_pair To create a foreign identity.）。 |
| `evidence_gt.per_option_paths` | A/B It’s... `chm_path`、`naip_path`。 |
| `options` | `[ {"key":"A","text":"Up"}, {"key":"B","text":"Bottom"} ]`。 |
| `gt` | Match target tab key(s)（`"A"` or `"B"`）。 |
| `id` | Like shape `l5_2_0`。 |

---

## L5-3 Camp selection (three won) ROI Select the best）

- **GT Determination of rules (summary)）**
  - Same chip Up three circles ROI（A/B/C），Inner Circle Radius `r_in` Fixed. Outer circle radius. `[R_out_min, R_out_max]` Average in-house multiscale sampling。
  - **Water hardening.**：The water surface ratio in the inner circle. ≥ P_water_hard It’s... ROI Direct sentencing is not optional.（invalid_by_water=True，No participation in comparison）。
  - Yes. ROI：The inner circle calculates the open penalty.（mean_in、std_in、frac_gt_open Wait.），Outer Circle calculation shielding reward（mean_ring、frac_ring_gt_shelter）；The sample will be re-elected after the reclassification. `camp_score = shelter_reward - open_penalty`。
  - There must be at least one.“Water traps.”（water_frac High but unchosen），And the right answer is the water ratio. ≤ P_water_ok；And he won at a steady radius.（win_rate_best、mean_margin Achieved）。
  - `gt` Yes. camp_score Highest and not water-disrupted option key（`"A"`/`"B"`/`"C"`）。

- **jsonl Field Meaning（evidence_gt And the top floor.）**

| Field Path | Meaning |
|----------|------|
| `evidence_gt.roi` | Three candidates. ROI Geometric definition of。 |
| `evidence_gt.roi.r_in` | Inner Circle Radius (pixels)），Fixed as 30。 |
| `evidence_gt.roi.r_out_range` | Outer circle radius range `[R_out_min, R_out_max]`，Like `[60, 85]`。 |
| `evidence_gt.roi.centers_rc` | Three kernel coordinates `{"A":[row,col], "B":..., "C":...}`。 |
| `evidence_gt.metrics` | Each option A/B/C Surface and Geometric Indicators。 |
| `metrics.*.water_frac_in` | The water surface is the ratio of the internal water surface to the internal water surface.（NDWI + Average value after threshold pool tolerance error）。 |
| `metrics.*.invalid_by_water` | Whether the water is in the inner circle ≥ P_water_hard And it’s not a choice.）。 |
| `metrics.*.in_mean` | Inside. CHM Average height。 |
| `metrics.*.in_std` | Standard deviation of inner circle height。 |
| `metrics.*.in_frac_gt_open` | Inside.“Open”Indicator: At multiple open thresholds“Height>threshold”The image ratio is evenly averaged.。 |
| `metrics.*.ring_mean` | Average outer circle height (for multiples) r_out Average）。 |
| `metrics.*.ring_frac_gt_shelter` | Outer circle“Cover”Indicator: in excess r_out、Under multiple mask thresholds“Height>threshold”The image ratio is evenly averaged.。 |
| `metrics.*.camp_score` | Camp score. = shelter_reward − open_penalty；If invalid_by_water and then -9999 No participation in comparison。 |
| `evidence_gt.stability` | Stability in multi-circle radius。 |
| `evidence_gt.stability.best` | Top-rated tab key（A/B/C）。 |
| `evidence_gt.stability.win_rate_best` | This option is multi-faceted r_out Next share of winnings（≥ P_win It’s the only way to keep the sample.）。 |
| `evidence_gt.stability.mean_margin` | The average lead against the second place（≥ Δ_score - I’ll keep it.）。 |
| `options` | `[ {"key":"A","text":"A"}, {"key":"B","text":"B"}, {"key":"C","text":"C"} ]`。 |
| `gt` | Best Camp Options Key（`"A"`、`"B"` or `"C"`）。 |
| `id` | Like shape `l5_3_0`。 |


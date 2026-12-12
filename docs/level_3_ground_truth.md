## L3 Task GT Determination of rules and procedures jsonl Fields

L3 No local points for the whole spatial structure hierarchy/Rectangle ROI，It’s the whole picture. CHM The generic field is：

- **Common Fields**
  - `id`：Sample unique identification (e.g., `l3_1_0`）。
  - `chm_path`：CHM The grid relative path。
  - `naip_path`：RGB Image Path。
  - `options`：List of options。
  - `gt`：Correct Options Key。

> Previewing，L3-1/L3-3 Yes. RGB and CHM Draw a dash cross, divide the whole picture into four quadrants.；L3-2 Do not draw any ROI or quadrant line。

---

## L3-1 Special Structural Location

- **GT Determination of rules (summary)）**
  - Basis `structure_type` Define one of five special types of structures (see above) `L3-1 Special structural rules.md`），In the whole picture. CHM Up extraction of lead structure connection fields or peaks：
    - `largest_high_value_patch`：High Value Deck（>P90）The largest area of connectivity in the world.。
    - `largest_low_value_gap`：Low-value gap（<P10）The largest area of connectivity in the world.。
    - `dominant_peak_cluster`：Local Peaks（5×5 The peak of the highest number of post-group points in the group (sliding windows)。
    - `largest_high_variability_region`：Local standard deviation（5×5）>P90 The largest in the world of connectivity。
    - `largest_flat_low_relief_region`：Height <P10 And local standards deviation <P10 The largest of the flat low-rise and up-and-down connectivity.。
  - Calculate the pixels of the dominant structure and see which quadrant it is located (top left)/upper right/lower left/lower right），♪ And map as ♪ `A/B/C/D`。
  - `gt` The key to the quadrant。

- **jsonl Field Meaning**
  - `structure_type`：One of the five categories above (strings)）。
  - `definition_params`：Thresholds and window parameters used for current structure type, for example：
    - `high_value_threshold_p90_m`、`low_value_threshold_p10_m`。
    - `local_std_window`、`high_relief_threshold_p90` Wait.。
  - `dominant_structure_size`：Number of image elements (areas) of the dominant structure）。
  - `runner_up_size`：Number of sub-structures, by components (if none) 0）。
  - `dominant_structure_location`：Main structure core coordinates `[row, col]`（Float）。
  - `dominant_quadrant`：Quadrant Key for the lead structure（`"A"`–`"D"`）。
  - `options`：Four quadrant options：
    - `key`：`"A"`–`"D"`。
    - `text`：`"upper left"`、`"upper right"`、`"lower left"`、`"lower right"`。
  - `gt`：and `dominant_quadrant` Unanimously.。

---

## L3-2 Overall height trends

- **GT Determination of rules (summary)）**
  - According to `trend_direction` Select Trends Direction：
    - `"left_to_right"`：Average column value, get a column mean curve。
    - `"top_to_bottom"`：Average line, get a row mean curve。
  - A single linear regression of a valid mean curve, slashed `slope`。
  - Decision rules：
    - If `slope ≥ Positive threshold` → Consider“increasing”。
    - If `slope ≤ Negative threshold` → Consider“decreasing”。
    - Otherwise,“no clear change”。
  - Options Set As“increasing/decreasing/no clear change”，`gt` For one of them (map to `"A"`/`"B"`/`"C"`）。

- **jsonl Field Meaning**
  - `trend_direction`：Trends in direction：
    - `"left_to_right"`：Left to Right。
    - `"top_to_bottom"`：Top to Bottom。
  - `slope`：Linear slash (floating points)）。
  - `intercept`：Cutt length (for debug Draw trend lines）。
  - `per_column_mean`：If `trend_direction="left_to_right"`，Give each column CHM Mean array。
  - `per_row_mean`：If `trend_direction="top_to_bottom"`，Give each line CHM Mean array。
  - `answer_text`：Human Readable Answer Text（"increasing"/"decreasing"/"no clear change"）。
  - `options`：List of three options：
    - `{"key": "A", "text": "increasing"}`，
    - `{"key": "B", "text": "decreasing"}`，
    - `{"key": "C", "text": "no clear change"}`。
  - `gt`：Correct Options Key（"A"/"B"/"C"），and `answer_text` Corresponding。

---

## L3-3 Special structures with the highest distribution

- **GT Determination of rules (summary)）**
  - Basis `structure_type` Define one of five categories of objective structure (see para. `L3-3 Special structural rules.md`），In the whole picture. CHM We got the target pixels./Two-value mask for point：
    - `high_value_pixels`：Height >P90 pixel。
    - `low_value_pixels`：Height <P10 pixel。
    - `peak_points`：5×5 Local Peaks。
    - `high_variability_pixels`：Local standard deviation >P90 pixel。
    - `flat_low_relief_pixels`：Height <P10 And local standards deviation <P10 Pixels。
  - Statistics of target pixels in four quadrants, obtained `quadrant_distribution`。
  - If the difference between the maximum quadrant and the second quadrant is the difference `quadrant_margin` ≥ Threshold (e.g., 0.10），The answer is the maximum limit of the target pixels.。
  - `gt` To lead quadrant keys（`"A"`–`"D"`）。

- **jsonl Field Meaning**
  - `structure_type`：One of the five types of structure mentioned above。
  - `definition_params`：Thresholds and window parameters used by the current structure type (e.g. P90/P10、Altitude to local standard deviation threshold equivalent）。
  - `quadrant_distribution`：Number of quadrants/Proportion distribution：
    - Like shape：
      - `"A": {"count": ..., "ratio": ...}`，
      - `"B": {...}`，`"C": {...}`，`"D": {...}`。
  - `dominant_quadrant`：The highest-level Quadrant for target structure。
  - `quadrant_margin`：Difference between maximum quadrant and second-causal limit ratio (absolute value)）。
  - `options`：Four Quadrant Options (Same as the one) L3-1）。
  - `gt`：and `dominant_quadrant` Unanimously.。


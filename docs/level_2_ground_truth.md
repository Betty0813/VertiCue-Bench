## L2 Task GT Determination of rules and procedures jsonl Fields

This level is based on rectangled areas（ROI）the number of square brackets and spatial location reasoning, as used in the field：

- **Common Fields**
  - `id`：Sample unique identification (e.g., `l2_1_0`）。
  - `chm_path`：CHM The grid relative path。
  - `naip_path`：RGB Relative Path of Image。
  - `roi`：ROI Dictionary, with `"A"`/`"B"`（Or just `"A"`），Value as `[c0, r0, c1, r1]` Rectangle Box。
  - `options`：list of options (if the task is to select a theme)）。
  - `gt`：Correct option key or answer。

---

## L2-1 ROI Mean/MedianBox

- **GT Determination of rules (summary)）**
  - Sample Single ROI-A，Promise. NoData Low percentage。
  - Calculate that ROI Average height `mean_A` and median `median_A`。
  - Each sample selects a statistical amount. `region_stat ∈ {"mean","median"}`：
    - If `region_stat="mean"`：Press `mean_A` The box is confirmed. GT，Sub-box As `0–2m`、`2–5m`、`5–10m`、`>10m`。
    - If `region_stat="median"`：Press `median_A` The box is confirmed. GT，Sub-box As `0–1m`、`1–2m`、`2–5m`、`>5m`。
  - `gt` To corresponds to the key（`"A"`–`"D"`）。
  - Anti-threshold measures: in GT Generation phase, use the whole picture first. CHM Colour bar range `[vmin,vmax]` Calculate with box boundary“The whole picture could be in boxes.” `Cand_global`，Mean/Median requests each `|Cand_global| ≥ 2`，Avoid locking the answer to the colour bar endpoint alone; for each candidate ROI，And use its height range. `[roi_min, roi_max]` Calculate `Cand_roi`，If at the corresponding statistical volume（mean or median）Under the box. `|Cand_roi|=1` Re-pick ROI，Make sure you need to make real mean./Medium-digit reasoning, not just looking. ROI Whether it’s completely in a fixed box.。

- **jsonl Field Meaning**
  - `roi`：`{"A": [c0, r0, c1, r1]}`，ROI-A Box。
  - `region_stat`：Type of statistical quantity used in this sample：
    - `"mean"`：Boxing by Average Height。
    - `"median"`：MiddleBox。
  - `mean_A`：ROI-A Average height of internal effective mitom）。
  - `median_A`：ROI-A Median number of internal effective mitometric heights (m)）。
  - `options`：Four-step inter-segment options (comparable to compartment)），Each：
    - `key`：`"A"`–`"D"`。
    - `text`：Inter-zone text (e.g., `"0–2m"`、`">10m"` or `"0–1m"` Wait.）。
  - `gt`：`region_stat` Options key for the box。

---

## L2-2 ROI Proportional reasoning（>T Percentage）

- **GT Determination of rules (summary)）**
  - Sample Single ROI-A。
  - Random selection threshold `threshold_T`（Integer meters），But only in the global domain. `[0,14]` With current sample CHM Colour strips `[vmin,vmax]` to avoid the occurrence of“Thresholds beyond the colour bar”♪ And lead to a color line ♪/The simple question below which you can answer or not judge。
  - Calculate ROI Internal height greater than `threshold_T` The image share `fraction_above_A`。
  - Press the number of partitions in the area：
    - `A: <25%`，`B: 25–50%`，`C: 50–75%`，`D: >75%`。
  - `gt` Set the box key。

- **jsonl Field Meaning**
  - `roi`：`{"A": [c0, r0, c1, r1]}`。
  - `threshold_T`：High threshold value used in the current sample T（M-M-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T）。
  - `fraction_above_A`：ROI-A Internal height greater than T The image share（0–1 Float）。
  - `options`：The percentage box option：
    - `key`：`"A"`–`"D"`。
    - `text`：Like `"<25%"`、`"25–50%"` Wait.。
  - `gt`：Correct box split key。

---

## L2-3 Local polar position (quadrant)）

- **GT Determination of rules (summary)）**
  - Sample Single ROI-A，And split the field-shaped dotted lines into four Quadrants in the preview。
  - Yes. ROI Internal search CHM Maximum value of the image and its quadrant：
    - Top left, top right, bottom left, bottom right, `A/B/C/D`。
  - Requires a significant advantage in a certain quadrant of the maximum value。
  - `gt` Keys for maximum value equivalency（`"A"`–`"D"`）。

- **jsonl Field Meaning**
  - `roi`：`{"A": [c0, r0, c1, r1]}`。
  - `max_height_quadrant_A`：Top left quadrant height (m)）。
  - `max_height_quadrant_B`：Top right quadrant height (m)）。
  - `max_height_quadrant_C`：Highest height (m) of lower left quadrant）。
  - `max_height_quadrant_D`：Highest height of lower right quadrant (m)）。
  - `options`：Four quadrant options：
    - `key`：`"A"`–`"D"`。
    - `text`：`"upper left"`、`"upper right"`、`"lower left"`、`"lower right"`。
  - `gt`：Quadrant keys with maximum height。

---

## L2-4 ROI Contrast

- **GT Determination of rules (summary)）**
  - Same one. CHM Take two non-overlapping ROI-A、ROI-B，Same size.。
  - Select a comparative statistical amount for each sample `region_stat ∈ {"mean","median","variance","fraction_above"}`：
    - `mean`：Compare average height。
    - `median`：Compare median。
    - `variance`：Altitude。
    - `fraction_above`：At threshold `fraction_above_threshold_T ∈ [6,10]` The image ratio above the rice。
  - Also specify a comparative direction `compare_type ∈ {"larger","smaller"}`：
    - `"larger"`：Question“Who’s bigger?？”。
    - `"smaller"`：Question“Who’s smaller?？”。
  - Quantified by Selected Statistics A/B Based on the difference between the two `compare_type` To judge the right answer.，`gt` Yes. `"A"` or `"B"`。

- **jsonl Field Meaning**
  - `roi`：`{"A": [...], "B": [...]}`，Two. ROI rectangle box。
  - `region_stat`：Type of statistical quantity used in this sample：
    - `"mean"` / `"median"` / `"variance"` / `"fraction_above"`。
  - `compare_type`：Comparative direction：
    - `"larger"`：Who’s got a bigger count?。
    - `"smaller"`：Whose statistics are smaller?。
  - Basis `region_stat` Different, there are corresponding fields：
    - If `"mean"`：`mean_A`、`mean_B`（Two. ROI Average height）。
    - If `"median"`：`median_A`、`median_B`（Median height）。
    - If `"variance"`：`variance_A`、`variance_B`（Height）。
    - If `"fraction_above"`：
      - `fraction_above_threshold_T`：High threshold T（Mee.，9–12 Random）。
      - `fraction_above_A` / `fraction_above_B`：Two. ROI Medium height greater than T The image share。
  - `options`：candidate ROI list, normally：
    - `{"key": "A", "text": "ROI-A"}`，`{"key": "B", "text": "ROI-B"}`。
  - `gt`：Consolidated `region_stat` and `compare_type` Right after. ROI Keys（"A" or "B"）。


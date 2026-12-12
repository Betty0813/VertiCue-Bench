## L1 Task GT Determination of rules and procedures jsonl Fields

This level is based on a high value reasoning of single or small points, with all tasks common to the base fields being:：

- **Common Fields**
  - `id`：Sample unique identification (e.g., `l1_1_0`）。
  - `chm_path`：CHM The grid relative path。
  - `naip_path`：RGB Image（NAIP）Relative Path。
  - `roi`：Point of interest coordinates, dictionary form, key point labels（`"A"`/`"B"`/`"C"`/`"D"`），Value as `[col, row]`。
  - `gt`：Correct answer, corresponding option key or text。

---

## L1-1 Single box

- **GT Determination of rules (summary)）**
  - Single point for sampling in active areas A，Read Height `height_A`（Units m）。
  - Determine the sub-box by the height of the area falling：
    - `A: 0–2m`，`B: 2–5m`，`C: 5–10m`，`D: >10m`。
  - `gt` Options for the corresponding area（`"A"`/`"B"`/`"C"`/`"D"`）。
  - Anti-treat approach: full picture first used when generating samples CHM Colour bar range `[vmin,vmax]` Calculate possible box collection `Cand_global`，Request `|Cand_global| ≥ 2`，Avoid“Look at the colour line end only. bin”；And I’ll ask for the same. A Not close. `vmin` Not close. `vmax`，Prevent use“Darkest/The brightest is the full graph polar”Shortcuts read the height.。

- **jsonl Field Meaning**
  - `roi`：`{"A": [col, row]}`，Single point A Pixels Coordinates。
  - `height_A`：Points A It’s... CHM Altitude (metres, floating points)）。
  - `options`：High box options list, each containing：
    - `key`：Options（`"A"`–`"D"`）。
    - `text`：Human readable inter-section text, e.g. `"0–2m"`、`">10m"`。
  - `gt`：Options key for the correct split box。

---

## L1-2 Single point threshold

- **GT Determination of rules (summary)）**
  - Single point for sampling in active areas A，Get height `height_A`。
  - Randomly Generate Thresholds `threshold_T`（Integer meters），But only in the global domain. `[0,14]` With current sample colour bars `[vmin,vmax]` to avoid asking for thresholds beyond the colour bar display。
  - If `height_A > threshold_T`，And the answer is“Yes”，Otherwise,“No”。
  - `gt` Directly `"Yes"` or `"No"`。

- **jsonl Field Meaning**
  - `roi`：`{"A": [col, row]}`，Single point A Coordinates。
  - `height_A`：Points A height (m)）。
  - `threshold_T`：The determination threshold for the current sample T（M-M-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T-T）。
  - `answer_yes_no`：Answer text based on height versus threshold（"Yes"/"No"），and `gt` Unanimously, for the sake of the subject.。
  - `gt`：Correct answer.（"Yes" or "No"）。

---

## L1-3 Sort Four Points

- **GT Determination of rules (summary)）**
  - Sample in active areas 4 A point of no overlap. A/B/C/D。
  - Read the height of the dots `height_A`/`height_B`/`height_C`/`height_D`。
  - Ordered from height to low, get a list in order (e.g., for example, `["B","D","A","C"]`）。
  - `gt` Strings connected with this order by comma (e.g., `"B,D,A,C"`）。

- **jsonl Field Meaning**
  - `roi`：`{"A": [...], "B": [...], "C": [...], "D": [...]}`，Four o’clock coordinates.。
  - `height_A` / `height_B` / `height_C` / `height_D`：height of four points (m)）。
  - `correct_order_high_to_low`：List of labels from high to low, such as `["B","D","A","C"]`。
  - `gt`：`correct_order_high_to_low` Strings that are comma-combined to allow the template to be rendered directly。

---

## L1-4 Difference Sub-Box

- **GT Determination of rules (summary)）**
  - Sample two non-overlapping points in the effective area A and B。
  - Calculating height deviation `height_difference = |height_A - height_B|`。
  - Set the compartment by the range：
    - `A: 0–1m`，`B: 1–3m`，`C: 3–5m`，`D: >5m`。
  - `gt` Set the box key（`"A"`–`"D"`）。
  - Anti-tightcuts: chip level requires colour band span `R = vmax - vmin` But small, avoid merely relying on R It narrows down to a single margin. bin；Point level to prohibit high-end proximity `vmin`、Height close to the other end. `vmax` It’s...“Polar anchor”Point is correct and requires the margin to be far away from the boundary of the compartments, thus preventing the margin slot from being directly extrapolated by reading only the colour bar range or the polar value。

- **jsonl Field Meaning**
  - `roi`：`{"A": [col_A, row_A], "B": [col_B, row_B]}`，Two-point coordinates.。
  - `height_A` / `height_B`：Two points height (m)）。
  - `height_difference`：Absolute value of two points of altitude (m)）。
  - `options`：List of differential box options, each containing：
    - `key`：Options（`"A"`–`"D"`）。
    - `text`：Human readable inter-section text, e.g. `"0–1m"`、`">5m"`。
  - `gt`：Options key for the correct differential box。


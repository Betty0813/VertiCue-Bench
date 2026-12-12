## L4 Task GT Determination of rules and procedures jsonl Fields

L4 Append level for trans-module。L4-1/L4-2 Based on“One. query CHM patch With multiple candidates CHM patch Matching score”Make sure. GT；L4-3 To counter-factual consistency（CHM swap），Based on multiple scales align_score OK. GT。L4-1 and L4-2 Use uniform matching fraction definition：

- **Matching fraction composition (concept)）**
  - `S_stats`：Overall statistical matching score (average)/Standard deviation/High value as a percentage）。
  - `S_struct`：Space structure matching score (down sampling relevance) + Quadratic Mean Difference）。
  - `S_sal`：Significant structure matching score (maximum high value spline)/Size of low-value space similar to position）。
  - `S_total = 0.4 * S_stats + 0.4 * S_struct + 0.2 * S_sal`，The range is about \[0,1]。
  - For each sample, yes. query patch With four candidates patch Calculate separately `S_total`，The answer is the greatest; if `best_score - second_best_score` The little sample was discarded.。

Common Fields：

- **Common Fields**
  - `id`：Sample unique identification (e.g., `l4_1_0`）。
  - `chm_path`：CHM Grid Path。
  - `naip_path`：RGB Image Path。
  - `options`：A/B/C/D Text description of the four candidates。
  - `gt`：Correct Options Key（`"A"`–`"D"`）。
  - `best_score`：The biggest of the four candidates. `S_total`。
  - `second_best_score`：Sub-large `S_total`。
  - `score_margin`：`best_score - second_best_score`，For ensuring exclusivity and stability。
  - For each candidate X∈{A,B,C,D}，- Yes, we do.：
    - `score_total_X`：The candidate. `S_total`。
    - `score_stats_X`：`S_stats`。
    - `score_struct_X`：`S_struct`。
    - `score_sal_X`：`S_sal`。
  - The above fields apply **L4-1 and L4-2**；**L4-3** Use `evidence_gt` Structure (see below)）。

---

## L4-1 RGB More ROI Match（RGB→CHM）

- **Mission understanding**
  - On one. RGB Rendering on whole picture 4 A rectangle ROI（A/B/C/D），Each ROI Corresponding CHM One candidate on top. patch。
  - Give one in person. CHM Crop Blocks `query_box`，Ask him which one is more likely to be with. ROI It’s... CHM Mode Match。

- **GT Determination of rules (summary)）**
  - In the whole picture. CHM Up sampling 4 It’s a one-size-fits-all. ROI Box, make up candidature A/B/C/D，Other RGB The texture is as close as possible.。
  - Take one. CHM Crop blocks as query：
    - In a sample，query It’s coming from somewhere. ROI Same position block。
    - In another sample.，query From 4 One. ROI Different places。
  - Yeah. query patch Candidates ROI It’s... CHM patch Calculate matching scores separately `S_total`。
  - Take `S_total` The biggest candidate is GT，- It’s a condition. `score_margin` Beyond threshold。
  - `gt` Keys for top-scoring candidates（`"A"`–`"D"`）。

- **jsonl Field Meaning**
  - `roi`：Four candidates. ROI rectangle frame coordinates：
    - Like shape `{"A": [c0, r0, c1, r1], "B": [...], "C": [...], "D": [...]}`。
  - `query_box`：query CHM Crop blocks in whole CHM Rectangle Box Up `[c0, r0, c1, r1]`。
  - Every candidate X Matching score：
    - `score_total_X`：Total Matching Scores。
    - `score_stats_X`：Statistical Characteristic Similarity Scores。
    - `score_struct_X`：Spatial structure resemblance fractions。
    - `score_sal_X`：Significant structural similarities score。
  - `best_score` / `second_best_score` / `score_margin`：The only correct entry to be used to ensure。
  - `options`：Four. ROI option, normally：
    - `{"key": "A", "text": "ROI-A"}` Wait.。
  - `gt`：The highest score-matched candidate key。

---

## L4-2 CHM More ROI Match（CHM→RGB）

- **Mission understanding**
  - Yes. RGB Rectangles on whole diagram ROI-A。
  - Right 2×2 Four grids. CHM Crop Blocks（A/B/C/D），Ask which one of the clippings is most likely to be the right one. ROI-A Yes. CHM Location and Structure in。

- **GT Determination of rules (summary)）**
  - In the whole picture. CHM Take one of them. ROI-A，As query Area and RGB Show rectangle box up sync。
  - Again. CHM Take four pairs of the same sizes as a candidate A/B/C/D：
    - Some of the samples, the candidates include ROI-A Same position block。
    - In another sample, four candidates came from the same country. ROI-A Different locations。
  - By ROI-A Corresponding CHM patch Yes. query，Yeah. 4 Count each candidate block `S_total`。
  - Take `S_total` Max. `score_margin` A candidate who meets the criteria is GT。
  - `gt` Key for the candidate（`"A"`–`"D"`），Text of the subject fixed as“upper left/upper right/lower left/lower right”。

- **jsonl Field Meaning**
  - `roi`：`{"A": [c0, r0, c1, r1]}`，RGB/CHM Medium ROI-A rectangle box。
  - `chm_boxes`：Four candidates. CHM Crop Block Location：
    - Like shape `{"A": [c0, r0, c1, r1], "B": [...], "C": [...], "D": [...]}`。
  - Every candidate X Matching score：
    - `score_total_X`、`score_stats_X`、`score_struct_X`、`score_sal_X`（Ham A/B/C/D Group four.）。
  - `best_score` / `second_best_score` / `score_margin`：and L4-1 Same meaning.。
  - `options`：Four-bit options：
    - `{"key": "A", "text": "upper left"}`，
    - `{"key": "B", "text": "upper right"}`，
    - `{"key": "C", "text": "lower left"}`，
    - `{"key": "D", "text": "lower right"}`。
  - `gt`：Keys matching the highest scores。

---

## L4-3 Counter-factal consistency（CHM swap，Only previews）

- **Mission understanding**
  - Same one. RGB Two for you. CHM：One for the real pair.（real），One for replacement from other samples.（swapped），Which one? CHM and RGB More consistent.。
  - Data source only 10-381/381（and L4-1/L4-2 Unanimously.）；Parameters from `configs/l5_config.jsonl` It’s... L5_2 Read。
  - Output only contains `previews/`（Do Not Generate previews_1）。

- **GT Determination of rules (summary)）**
  - Constraints：swapped and real Mean in whole chart、P95 Close to altitude.（ε_mean、ε_p95）。
  - Definitions RGB↔CHM Space Alignment Scores `align_score`（Gray Gradient with CHM Sampled at multiple scales Spearman Relevant mean）。
  - Just... real It’s... align_score Quite above swapped（win_rate ≥ P_win，and A_real - A_swapped ≥ Δ_align，A_real ≥ A_min）Keep samples when you want to。
  - Left and Left Random: Left is real then `gt="A"`，Right real then `gt="B"`。

- **jsonl Field Meaning（evidence_gt And the top floor.，L4-3 Counter-factal consistency）**

| Field Path | Meaning |
|----------|------|
| `evidence_gt.order` | Left and right options real/swapped：`{"A": "real"|"swapped", "B": "real"|"swapped"}`。 |
| `evidence_gt.swap_source` | real and swapped Source ID。 |
| `evidence_gt.swap_source.real_chm_path` | Real pairing. CHM Relative Path。 |
| `evidence_gt.swap_source.swapped_chm_path` | It’s replaced. CHM Relative Path（L4 Data source not available land_cover，No, not really. dominant_lc Wait.）。 |
| `evidence_gt.align` | Multiscale RGB↔CHM Align fractions。 |
| `evidence_gt.align.scales` | Set below sample scale, for example `[4, 8, 16]`。 |
| `evidence_gt.align.corr_real` | On all scales. real It’s... Spearman Related (Greyscale structural chart) vs CHM）。 |
| `evidence_gt.align.corr_swapped` | On all scales. swapped It’s... Spearman Relevant。 |
| `evidence_gt.align.win_rate` | real Better than at all scales swapped Percentage（1.0 It means more stable and aligned.）。 |
| `evidence_gt.align.A_real` | real Aggregation of the align_score（Multiscale related mean）。 |
| `evidence_gt.align.A_swapped` | swapped Aggregation of the align_score。 |
| `evidence_gt.align.margin` | `A_real - A_swapped`，For filtering GT Stable Sample。 |
| `evidence_gt.per_option` | Each option A/B Statistical and alignment information。 |
| `evidence_gt.per_option.*.type` | `"real"` or `"swapped"`。 |
| `evidence_gt.per_option.*.mean_h_m` | The... CHM Average height (metres)）。 |
| `evidence_gt.per_option.*.p95_h_m` | The... CHM 95 Altitude (m)）。 |
| `options` | `[ {"key":"A","text":"left CHM"}, {"key":"B","text":"right CHM"} ]`。 |
| `gt` | and real Options key for the location（`"A"` or `"B"`）。 |
| `id` | Like shape `l4_3_0`。 |


# Task definitions

Use these task descriptions together with [Task Generation](construction.md#task-generation) and the released QA.
---
L1：Test single point information (no cognitive)）【ROI：Points】
Objective: To verify whether the model is capable of CHM When“Mark Field”Read and understand (point, threshold, sort, margin)），Minimize the introduction of spatial structures and semantics。

---
L1-1 Single box（point binning）
- Study capacity：CHM Single point numerical semantic decoding (absolute height)→Category）
- Title: Single (boxing)）
- Example:：
Figure winner point A。Question: Point A The crown height is most likely to belong to which area.？
A. 0–2m B. 2–5m C. 5–10m D. 10–20m E. >20m
- Sample Screening Constraint：
  1. Points A It’s... CHM Values must be far away from the compartment boundary.：dist_to_boundary(A) >= m_margin
  2. Points A Don’t fall. NoData/water/A clear anomaly area
  3. The number of samples per compartment is as balanced as possible (prevent modeling a priori distribution)）
  4. Anti-shortcut: Point A Around RGB Texture doesn’t predict that. bin（Through“2D-only baseline Close Random”Sifting can steal samples.）

---
L1-2 Single point threshold（point threshold）
- Study capacity: absolute threshold judgement（>T Second Category）
- Puzzle: Judgement
- Example:：
Points A is the height greater than 15m？（Yes/No）
- Sample Screening Constraint：
  1. |CHM(A) - T| >= m_margin（It’s far enough from the threshold.）
  2. Positive and negative balance（>T and ≤T Close to number）
  3. Points A Not close. ROI Boundary or feature boundary (avoids mixing images introducing noise）

---
L1-3 Sort Four Points（ranking）
- Study capacity: relative comparison and sorting (no absolute designation is required, but correct comparison)）
- Puzzle: Sort of four points (highest)→Minimum）
- Example:：
Will A、B、C、D Four points sort from height to low
- Sample Screening Constraint：
  1. Four. CHM Values are strictly singled out：max - second_max >= delta_margin
  2. Do not get too close to the four-point distribution (avoid the same tree crown image causing high proximity).）
  3. Don’t leave it at four. RGB Extrapolation of the height of extreme visual clues (high shadow, apparent excessive difference in canopy scale, etc.)），Otherwise... PNG-only Maybe you’re right.

---
L1-4 Difference Sub-Box（A-B difference binning）
- Study capacity: margin reasoning (value difference)→Category）
- Puzzle: Single (Blag box)）
- Example:：
Points A With Point B The altitude is closer to which area.？
A. 0–2m B. 2–5m C. 5–10m D. >10m
- Sample Screening Constraint：
  1. | (CHM(A)-CHM(B)) - boundary | >= m_margin（The margin is also far from the border.）
  2. A/B No one should be left in the same high-value, continuous centre of the speck (otherwise, the margin is too small and vulnerable to noise)）
  3. Control A/B Yes. RGB Visible differences not to be seen on“I can see that from the moment I saw it.”，Avoid PNG-only Take a shortcut.

---
L2：Local Geometric Logic (No Awareness)）【ROI：region】
Objective: To move from point to regional statistical and local polar positions, and to keep from introducing semantic understanding。

---
L2-1 ROI Mean/MedianBox（mean/median binning）
- Study capacity: regional statistics (average)/median）+ Box Classes
- Title: Single
- Example:：
ROI-1 Which is the most likely level of average height?？
A. 0–2m B. 2–5m C. 5–10m D. 10–20m E. >20m
- Sample Screening Constraint：
  1. ROI Fixed size (e.g., 64×64 or 128×128）And don’t cross the image boundary.
  2. ROI Internal NoData Percentage < A threshold value (e.g., 1%）
  3. mean(ROI)（or median）Departure bins There’s a balance on the border.
  4. ROI No excessive mix of features should be included to cause statistical instability (the available margin ceiling is limited or is otherwise specifically used)“High margin”Subset to separate the difficulty）

---
L2-2 ROI Proportional reasoning（fraction above threshold）
- Study capacity: coverage estimates after the threshold is double-valued（“High-value area ratio”Concept）
- Title: Single (four-track)）
- Example:：
Yes. ROI-2 Medium, height > 15m Which option is the more closely connected pixels?？
A. <25% B. 25–50% C. 50–75% D. >75%
- Sample Screening Constraint：
  1. The real one’s far away. 25/50/75% Borders (e.g., at least different) 8–10%）
  2. ROI There must be enough heights inside./Low pixels (avoid all) 0 Or full height leads to a simple question, so we can separate the issues. easy Subset）
  3. If RGB The open space is visible in there./The difference in canopy leads to a pictogram 2D Guess, you should be removed or added“2D baseline Less chance”Constraints

---
L2-3 Local polar position（argmax quadrant）
- Study capability: local spatial reasoning (polar point position)/Quadrant）
- Title: Single (four qualls)）
- Example:：
Yes. ROI-3 Inside, where is the highest point more likely to be?？
A. upper left B. upper right C. lower left D. lower right
- Sample Screening Constraint：
  1. ROI Max. value in“Highlight”：max - percentile95 >= delta_margin（Avoid noise peaks.）
  2. Maximum value is stable: within the limit top-K Pixels are significantly higher (e.g., top-20 Pixels ≥60% Set in the same quadrant）
  3. Exclude“Mt. and evenly distributed”It’s... ROI（Otherwise, the Quadrant answers are not the only ones.）

---
L2-4 ROI Contrast（ROI stats comparison）
- Study capacity: regional statistical comparisons (average)/median/High value as a percentage/variance）
- Title: Single
- Example:：
ROI-A and ROI-B Which one? ROI The average height is larger.？
A. ROI-A B. ROI-B
- Sample Screening Constraint：
  1. The variation in the comparison indicators is large enough：|mean(A)-mean(B)| >= delta_margin
  2. Guaranteed interference: in RGB Up there.“They’re all green./Texture close.”，Avoid 2D I can see it directly.
  3. ROI Same size.、NoData Control is consistent.

---
L3：Understanding of spatial structure (full picture)）
Objective: From“Local ROI”Raise to“Full Chart Structure”：Quadrant distribution, overall movement, space gathering. No semantics, if you are right.“High/Low-value structure”It’s all about sensitivity.“Special semantics”It’s working.“High Creature Fracture/Low-value gap”Waiting for geometry to replace）。

---
L3-1 Special Structural Location（where is the structure）
- Study capacity: global positioning + D. D. D. D. D. + SpaceAssessment Recognition
- Title: Single (four qualls)）
- Example:：
By “Height > 20m A continuous high value speck” As a target structure, it is located at what quadrant.？
A. upper left B. upper right C. lower left D. lower right
- Sample Screening Constraint：
  1. Target structure is...“Gather and dominate.”：High pixels in target quadrants as a proportion of high pixels in the full picture ≥ 60%（Modifiable）
  2. The remaining quadrants must not appear on the same scale as the second largest speck (the only correct limit guaranteed).）
  3. Exclude“High value evenly spread”and the Quantum）

---
L3-2 Overall height trends（global trend）
- Study capacity: global gradient/Trends in Judgements (left)→Right, top.→Down）
- Title: Single (up)/decreasing/Basically unchanged）
- Example:：
The height of the map is closer from left to right.：
A. increasing B. decreasing C. no clear change
- Sample Screening Constraint：
  1. Create a table of values by column (or row) in the full chart 1D Curve, Plot Slash：|slope| >= slope_margin
  2. Exclude“Diagonal Gradient + Noise”The sample that led to the lack of visible trends in the left and right.
  3. Exclude“It’s a very local spot.”Samples of dominant mean but not trend (colleges can be used: ranking trends to replace mean trends)）

---
L3-3 Special structures with the highest distribution（dominant quadrant by count/area）
- Study capacity: global statistical distribution (what quadrant)“Up to”）+ Cross-quadrant Comparison + General spatial distribution
- Title: Single (four qualls)）
- Example:：
Height > 15m Which of the four quadrants is the largest of the pixels.？
A. upper left B. upper right C. lower left D. lower right
- Sample Screening Constraint：
  1. The difference between the maximum quadrant and the second uniable is left (e.g., ≥ 10% Absolutely.）
  2. Exclude“Almost even distribution”Samples of the
  3. If RGB There’s a clear shadow on it./The terrain leads to unicodedness. 2D Guessed, and passed. 2D baseline Sifting or Counterfact Checking

---
L4：Trans-modular Perception（RGB ↔ CHM Match/Corresponding）
Objective：
Assess whether the model is available RGB and CHM It’s not about reading alone. CHM，It’s about determining whether the area in different patterns matches geometrically. To avoid limiting the task to“Whether to find the same location”，We define the correct answer as a candidate with the highest cross-module matching score for the query object in the given candidate.，GT It could be the original same location area, or it could be the area with the most matching position but geometry pattern.。

---
L4-1 RGB More ROI Match（RGB→CHM）
- Study capacity：
Trans-modular relativity (will be given) CHM High-level mode map of the crop RGB Candidatures in the Figure ROI）
- Puzzle：
Single (four) ROI Select one）
- Example:：
RGB Figure is marked ROI-A/B/C/D；One at a time. CHM Crop Blocks。
Question: Which one? ROI Geometric mode of the CHM Crop blocks are the most consistent？
- GT Definitions：
Calculate CHM Crop blocks with four candidates ROI , the highest score of the cross-module matching score ROI As the correct answer。
  - If the crop comes from a certain ROI the same location as the ROI The highest score should normally be given.；
  - If the crop is not from four ROI in any of the four candidates, the highest score of the match is still in the four candidates GT。
- Sample Screening Constraint：
  1. Four. ROI It’s... RGB Textures should be as close as possible (especially in vegetation sites).），Avoid modeling only 2D Appearance answers directly.；
  2. Four candidates. ROI And queries CHM There must be a differentiated match score difference between the crop blocks to ensure the highest possible selection of the only candidates；
  3. The difference in the matching score between the correct and sub-optimal entries should reach the set residual (e.g., ≥ score_margin），Avoiding the unstable answers.；
  4. If the candidate contains the same position ROI，As a strong positive sample; if not included, the query block is required to be given the highest score ROI There are still clear advantages in statistical characteristics and spatial structure；
  5. Excludes big alignment errors、NoData Sewing, border resampling anomalies, etc., interfere with samples calculated by matching scores。

---
L4-2 CHM More ROI Match（CHM→RGB）
- Study capacity：
Reverse relativity (from given RGB ROI To match the most consistent. CHM Crop Blocks）
- Puzzle：
Single (four) CHM-chip Select one）
- Example:：
Done. RGB One of them. ROI，Give them four dimensions at the same time. CHM-chip（A/B/C/D）。
Question: Which one? CHM-chip Geometric mode of the ROI Best-case scenario.？
- GT Definitions：
Calculated RGB ROI With four. CHM-chip , the highest score of the cross-module matching score CHM-chip As the correct answer。
  - If four chip Existence with that ROI The true counterpart of the same position, which normally gets the highest score；
  - If four chip Neither of the same position blocks, but still the highest score of the four candidates. GT。
- Sample Screening Constraint：
  1. Four. CHM-chip It must be distinguishable in geometry, at least with significant differences in mean, variance, high-value ratio or space layout；
  2. Four candidates. chip And queries ROI There must be a clear match score sorting between them and the highest candidate for the only；
  3. The difference in the matching score between the correct and sub-optimal entries should reach the set residual (e.g., ≥ score_margin），Avoiding answers is not the only one.；
  4. If the same location is used, it can be considered as a strong match for the candidate; if all are non-same candidates, the highest score is required chip Still clearly above the other jamming items.；
  5. If you use a colour bar, all CHM-chip Consistent visual mapping (with min/max、Same palette），Avoid modeling using false leads like brightness deviations。

---
L4-3 Counter-factal consistency（Counterfactual CHM Swap）
- Study capacity: causal use CHM（CHM Change→Answers are ready.），And the consistency of the model.
- Title: Single
  1. Consistency choice: for the same RGB，Two. CHM：CHM-real and CHM-swapped。Question: Which one? CHM and RGB More consistent.？
- Example:：
Same RGB + Two. CHM（Real/Swapped）。Question: Which one is more likely to be with RGB Match？A. Real B. Swapped
- Sample Screening Constraint：
  1. swapped It has to come from a region of varying degrees of distribution./The scenes, which turn the key conclusions (e.g., Real There’s mature forest high-value specks.，Swapped Nothing.）
  2. swapped No, no, no.“A clear forgery.”（NoData (Standing, stitching, resolution different) artifact Choose the right one.
  3. Two. CHM visual map of the min/max/palette），Avoid cheating with a whole light-and-black-button.

---
L5：Combining cognitive (semantics) + Geometry) and causal tests
Target: You. intro CENTRAL: IN 2D By the way, whether the model is in effect or in consequence. CHM（And you can get it. counterfactual + MCoT Proof）。

---
L5-1 Syntax+Geometric Constraint Selection ROI
- Study capacity: Joint conditions satisfied (textual) + Geometric threshold）
- Punctuation: Single (multiple) ROI Select one）
- Example:：
Yes.4 Selection of regions from among candidates that meet both of the following conditions:：
  1. Texture Presentation{forest/shrubland/water}Characteristics；(Three semantic categories by jsonl Yes.target Field OK)
  2. Corresponding area CHM Average height Drop{range}Internal。(Scope by jsonl Yes.T_range_m Field OK)

- Sample Screening Constraint：
  1. Only correct: only one is allowed ROI Two conditions are met.
  2. Design interference：
    - At least one. ROI Texture like a crown but height ≤15m（“shrubland/The Young Forest Trap”）
    - At least one. ROI Height >15m But the texture doesn’t look like a crown.（“Unusual/Edge/Non-vegetation trap”）
  3. Texture Similarity Control：ROI The Chamber NDVI/Colour distribution close (if available)），Enhanced“2D Dissensed.”

---
L5-2 Cognitive distinction: mature high crown forests vs low-stature shrubland/young forest
- Study capacity: use CHM Broken 2D Semanmatic (same as“Green”，But the heights are different.）
- Title: Single
- Example:：
Two. patch（Patch-1 / Patch-2），RGB Texture is very close. Ask: Which is more likely to be“mature high-canopy forest”？
A. Patch-1 B. Patch-2
- Sample Screening Constraint：
  1. Two. patch It’s... RGB High resemblance (colored histogram)/Texture statistics/CLIP embedding It’s all close.）
  2. Two. patch It’s... CHM Large and stable differences: for example mean_diff >= 8m and the difference in the ratio of high values ≥ 20%
  3. Exclude strong shadows, obvious scale differences, etc.“Pure 2D It’s a good lead.”Samples of the
  4. Only one semantic answer is allowed (to avoid both being like mature forest but high altitude).）

---
L5-3 “Camp selection”Task: Open + Close-knear shield (structured perception) + Geometry）
- Study capability: structured spatial reasoning (open internal, adjacent area shield)/Asylum）+ Multi-conditional decision-making
- Title: Single (in) 3 One. ROI Best selected）
- Example:：
Here. 3 One candidate camp ROI-1/2/3。Select the best camp available：【No definition. Let the model understand.】
  - ROI Open as wide as you can inside.；
  - ROI There’s a barrier around here.。
Which one? ROI？
- Sample screening restrictions (suggested)“Inside./Outer rings”The only answer to statistical construction）：
  1. Define the inner circle R_in（ROI♪ And the outer ring ♪ R_ring（ROI I’m going to expand a number of pixels into formation. ring）
  2. The only correct entry to be satisfied：
    - mean(CHM(R_in)) <= T_open and std(CHM(R_in)) <= T_flat（Open and flat.）
    - mean(CHM(R_ring)) >= T_shelter or fraction(CHM(R_ring)>T) >= p（There’s a barrier around here.）
  3. Other candidates ROI As interference.：
    - Some are open inside, but also around.）
    - Some of them have a barrier around, but not sufficiently open inside./Too high.）
  4. RGB As a result of“Semantic Reasonability Aid”，But don’t let the camp answer be clearly naked./A strong lead like a road is a direct decision (or it becomes a direct decision) L0 Title）

------------------0313 Anti-threshold measures---------------
1. L1-2/L2-2 the threshold range selected from the original [0,14] Random selection, becomes [0,14] And the color strips.[vmin,vmax] Select randomly from the intersection after the intersection to prevent asking for a threshold beyond the colour bar It’s gonna make the subject a problem.“Read the top of the bar/Bottom”or undecided
2. 
Down here. **L1-1 / L2-1（Absolute box）** and **L1-4（Difference Sub-Box）** It’s...“Anti-Tool Filter”Just be more specific. I’ll press.“**What’s the shortcut? → How? → How can we fix it without throwing samples?**”and the method of giving a set of rules for direct landing (and recommending default over-simulation)）。

One condition for the unification.：**You must have the filters and...“The color strips. vmin/vmax The calculations are exactly the same.”**，Otherwise, you’re at the generation stage.“No shortcuts”，But the color strip numbers that the model sees on the map correspond to another set of numbers, and the filters fail.。
---

## I. Absolute box classification（L1-1 / L2-1）Anti-shortcut filters

### 0）The most common of these questions.“Shortcut”What is it?？

You’re now. CHM The colored strip is... **Each sample adapts itself. min/max**，The option box is a fixed-m3 value boundary, for example.：

* L1-1：0–2 / 2–5 / 5–10 / >10
* L2-1 mean：Ibid.
* L2-1 median：0–1 / 1–2 / 2–5 / >5

**Shortcut 1：You can exclude the color bar endpoints only./Determine options (no point)/No Statistics）**
If the colour bar shows `[vmin, vmax]` It’s completely falling on one of them. bin Inside, then.：

* Yeah. L1-1：It’s all here. bin → Points A The answer to this question is determined by the color strip.
* Yeah. L2-1：Any ROI It’s... mean/median And here it is. bin → ROI The statistical question is determined by the color strip.

**Shortcut 2：Yeah. L2-1 So, just... ROI The inner height is one. bin，mean/median It’s gotta be there. bin（No need.“Statistical reasoning”）**
And that kind of question becomes“Look. ROI Whether to cross borders”，Not the estimated mean/median。

---

## A. L1-1（Filters for single-point sub-boxes (focuss) “The only answer for the colour endpoint is the answer”）

### A1）Hard filter: Colour End cannot answer“The only one locked to death.”

Definitions L1-1 bins（Example:）：

* A：[0,2)
* B：[2,5)
* C：[5,10)
* D：[10, +∞)

Use only colour bar peer `[vmin, vmax]` Can be rolled out“Pool of Possible Options”：

* A Maybe. ⇔ `vmin < 2`
* B Maybe. ⇔ `vmax > 2` and `vmin < 5`
* C Maybe. ⇔ `vmax > 5` and `vmin < 10`
* D Maybe. ⇔ `vmax > 10`

Remember `Cand_global` Set options to meet conditions。

**Rules (recommendations are mandatory)）**

* Request `|Cand_global| ≥ 2`
* Or this one. chip **Not for L1-1 Problem**（Because whatever you do, the answer is the same.“The whole picture’s locked to death.”）

> This is the step.“Chip Level”Filter: The dots are useless, so they can only be replaced chip（But this one... chip Still available for other tasks）。

### A2）Soft filter: avoid points A Right on the full-chart polar value（min/max A short cut for anchors）

If the dots A It’s the darkest picture./Brightest (close) vmin or vmax），Models may be used directly.：

> “A=Darkest → Height≈vmin → Look. vmin Which one? bin”

This is more than...“Read the color strips+Decoding Colour”More like speculation.。

**Rules (recommended, largely clean sample volume)）**
Sample Point A After calculation `hA`，Request：

* `hA ∈ [vmin + δ_ext, vmax - δ_ext]`

Recommendations `δ_ext`：

* `δ_ext = max(0.10m, 0.02*(vmax-vmin))`

If you don’t, you’re gonna have to. **Re-mining Point A**（Same one. chip It’s usually easy to try more in.）。
---

## B. L2-1（ROI mean/median Filters (focuss) “You can answer without counting.”）

L2-1 There are two shortcuts to be protected.：**Full-map peer locked to death**、and **ROI Locked to death.**。

### B1）Hard filter: Full Chart End cannot lock the answer (same as L1-1 It’s... Cand_global）

Yeah. mean In the box.（0/2/5/10），Yeah. median In the box.（0/1/2/5）。

**Rules (recommendations are mandatory)）**

* `|Cand_global| ≥ 2`
* Or this one. chip Not for L2-1（Because I don’t care. ROI Where?，mean/median They’re locked to death.）

### B2）Key Filter：ROI The height of the body cannot be reduced to a single. bin（Otherwise, no statistics are required.）

For a candidate ROI（region A），You can come from the original. CHM It’s a direct count. ROI Inner Active Altitude Gather `H_roi`，Got it.：

* `roi_min = min(H_roi)`
* `roi_max = max(H_roi)`

Same thing.“Inter-zones and bins The intersection of”Got it. `Cand_roi`。

**Rules (Very recommended)）**

* Request `|Cand_roi| ≥ 2`
* Or else this question. ROI）Yes“**No, I don’t think so. mean/median** And it’s guaranteed to fall on some other. bin”The title
  → **Reclaim ROI Location**（Hold chip No change）

This is the most direct step you can make.“L2-1 It’s a real count.”And it doesn’t change visual appearances like a regular strip.。

### B3）Alternative enhancements: ensuring mean/median No, it’s not.“♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪ ♪”

Even if `Cand_roi ≥ 2`，It could be.“ROI Lee. 99% All of them. bin，A little noise crossing the border”，This kind of problem model might depend on“Look at the main color.”Just guess. It’s a weak statistical point.。

You can make one.**Low-cost enhancements**（Not as much as the injury sample.）：

* Yeah. mean Question: Request `std_roi ≥ s_min`（For example... 0.5m）

* Or ask. ROI At least. `p_min` ♪ The image fell ♪**Non-Main bin**（For example... ≥10%）

* Yeah. median Theme: Better fit median The essence of it is...

  * Request“There’s a competition around the location.”，Like what? `P45` and `P55` Cross bin（or distance>A threshold value）
  * But it’s more complicated. It’s first. `std_roi` Approximate replacement

---

## II. BORDER BORDER BORDER（L1-4）Anti-shortcut filters

L1-4 option is the margin bins：

* A：0–1
* B：1–3
* C：3–5
* D：>5

When you adapt to the color strip, the most dangerous shortcut comes from two amounts.：

### 0）L1-4 A typical shortcut.

**Shortcut 1：The color strip range is the only thing that can be determined./# So narrow the answer down #**
Because it’s for any two points.：
[
|A-B| \le (vmax - vmin) = R
]
So...：

* If `R < 1` → It’s a choice. A
* If `1 ≤ R < 3` → It’s possible. A or B
* If `3 ≤ R < 5` → It’s possible. A/B/C
* If `R ≥ 5` → It’s possible in four.

**Shortcut 2：Points A、B Select the full graph polar value（min/max）Time, margin≈R，The answer is almost determined by color strip numbers.**
Models don’t even need them.“Colour of the reading point”，Just look.：

* A It’s the darkest.、B ♪ The brightest ♪ → `|A-B| ≈ R` → According to R Which one? bin Direct answer

---

## C. L1-4 Specific filtering measures

### C1）Chip-level filter: range of colour strips R The only answer that can’t be confirmed is that

Calculate `R = vmax - vmin`（Same as Rendering）。

**Rules (recommendations are mandatory)）**

* Request `R ≥ 1 + δ_R`

  * Recommendations `δ_R = 0.1m` or 0.2m（Avoid border shaking）
* Or this one. chip **Not for L1-4**（Because whatever the point, the margin is going to fall. 0–1）

> Not this one.“Waste chip”：range It’s too small. chip Still available L1-1/L2-1 Wait for the absolute mission.。

If you want to make it, L1-4 Four is more balanced.：

* “All four is possible.”_Other Organiser `R ≥ 5 + δ_R`
* “At least three steps work.”_Other Organiser `R ≥ 3 + δ_R`

### C2）Point filter: Disable “One end sticker vmin、Another end vmax”（min/max The anchor is right.）

Sample to Point A、B Retrieve real height `hA, hB`。

**Rules (Very recommended)）**

* No appearance.：

  * `min(hA,hB) ≤ vmin + δ_ext` and `max(hA,hB) ≥ vmax - δ_ext`

Recommendations `δ_ext` Formerly：

* `δ_ext = max(0.10m, 0.02*R)`

Not satisfied → **Re-do the right. (A,B)**

> This one is... L1-4 The most critical.“Anti-speculation”One of the rules, usually doesn’t hurt the sample, because you can change the numbers on the same map.。

### C3）Difference bin Border buffers (assured) label Luo-jun!）

Yes. `d = |hA - hB|`，It’ll fall into some kind of... bin。

**Rules (recommendative)）**

* Set `δ_bin = 0.20m`
* Request d To the nearest border. {1,3,5} Distance ≥ δ_bin

  * Or we’ll reset it.

### C4）Optional: Avoided“Difference≈0 Quantified Noise”

CHM Precision is... 0.01m（×100），So there’s a lot of them.“Almost equal.”The point is right, Jean. A It’s too big, too easy.。

If you want to control the distribution of the difficulty, you can add one.：

* Request `d ≥ d_min`（Like what? 0.15m or 0.2m），Or we’ll reset it.
  （This one’s for difficulty./Balance, not the necessary counter-trend.。）

---

## III. The most practical method of landing: writing filters as“Weak information only baseline There’s no one to solve it.”

To be simple, uniform and interpretable, I suggest you make the reverse shortcut filtering a word.：

> **If one“Weak baseline”Without looking at the key regional details/The only answer that can be determined without critical calculations is to reject the question (or re-mining)/Reclaim ROI）。**

Weak baseline corresponding to three types of tasks：

* **L1-1**：Read-only `[vmin, vmax]` → Cand_global Whether or not to be unique？
* **L2-1**：Read-only `[vmin, vmax]`（and `[roi_min, roi_max]`（ROI range）→ Cand Whether or not to be unique？
* **L1-4**：Read-only `R=vmax-vmin`，And if (A≈vmin & B≈vmax) → Whether or not to be unique？

You’re in this writing. paper Lee’s very well explained.：**We’re over-excluded. colorbar-range shortcut**。
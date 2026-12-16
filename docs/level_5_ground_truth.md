# L5 · Joint semantic and geometric decisions

The [builder](../scripts/gt_l5_build.py) uses the [frozen parameters](../configs/l5_config.jsonl). The legacy keys `L5_1`, `L5_3` and `L5_4` govern the released SGF, CMD and OSP tasks, respectively. The configuration contains one JSON object. Diagnostic fields record calibration history. Read the active task settings for the released parameters.

## L5-1 · Semantic–Geometry Fusion (SGF)

Select the unique candidate among A–D that matches the requested land-cover class and whose masked mean height falls within the specified interval, including both endpoints. Forest and shrubland use green vegetation pixels with NDVI above 0.20. The water mask requires NDWI above 0.20, NDVI below zero and normalized NIR below 0.25. The support must include at least 100 pixels and at least 5% of the valid region. A box measurement of the full candidate can differ from its masked mean.

Use the stored calibrated interval for scoring. The question displays rounded bounds. For `l5_1_8` and `l5_1_87`, the displayed interval is 5.0–6.5 m. The stored interval is 4.930–6.566 m. The masked means of B in the first question and C in the second are 4.961305 m and 4.972027 m. Both meet the calibrated criterion.

## L5-2 · Canopy Maturity Discrimination (CMD)

Compare the upper and lower candidates. Use the land-cover class and the fraction of 11 equally spaced class-specific thresholds strictly exceeded by the mean height. The thresholds include both endpoints of the calibrated interval. Scores of at least 0.8 and at most 0.2 define the high and low structure groups. Apply the group requested for the target class. These categories describe canopy structure and do not establish biological age.

## L5-3 · Open–Shelter Planning (OSP)

Evaluate A, B and C using an interior disk of radius 30 pixels and surrounding annuli with outer radii 60, 64, 68, 72, 76, 80 and 85 pixels. Normalize each feature across candidates. Reward ring mean height and the ring fraction above the shelter threshold. Penalize interior mean height, standard deviation and the fraction above the openness threshold. The five features have equal weights.

Average interior water fractions across NDWI thresholds 0.17, 0.22 and 0.27 with normalized NIR below 0.29. Exclude candidates at or above 50% water. Select the highest-scoring eligible candidate and require its water fraction to be at most 20%. With multiple eligible candidates, require a lead of at least 0.25. The reported rule uses the aggregate structural score and the margin. The legacy generator stores a constant win_rate_best, which must not be interpreted as an observed frequency across radii. A circle-tool query summarizes the disk. It does not supply the full reference score.

## Error analysis

Use the final reference to identify correct choices before applying the two diagnostic criteria. For OSP, diagnostic structural optimality is assessed before water exclusion. See the [reviewed candidate attributes](metadata/reviewed_l5_candidates.csv).

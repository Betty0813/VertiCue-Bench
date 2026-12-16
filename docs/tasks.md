# VertiCue-Bench tasks

The main benchmark contains 1,517 questions across 17 tasks. The geographically independent set contains 126 questions and is evaluated separately. Heights are in meters. Use the options, thresholds, direction and target class specified by each question.

| Task | Operation | Answer |
| --- | --- | --- |
| L1-1 HC | Classify a point height | One of four bins |
| L1-2 HT | Compare a point height with the stated threshold | Binary judgment |
| L1-3 RHR | Rank four marked points by height | Exact complete order |
| L1-4 HDC | Classify the absolute height difference | One of four bins |
| L2-1 CT | Classify a regional mean or median | One of four statistic-specific bins |
| L2-2 TCE | Estimate the fraction above the threshold | Coverage bin |
| L2-3 PL | Locate the regional maximum | Quadrant |
| L2-4 STC | Compare a specified statistic | Region A or B |
| L3-1 DSL | Locate the dominant structure | Quadrant |
| L3-2 TD | Determine the trend in the stated direction | Increase, decrease or no clear change |
| L3-3 GSD | Compare the spatial distribution of the target | Quadrant |
| L4-1 RGM | Match a CHM pattern to RGB candidates | RGB region A–D |
| L4-2 CGM | Match a marked RGB region to CHM candidates | CHM crop A–D |
| L4-3 CC | Identify the CHM consistent with a fixed RGB image | Left or right |
| L5-1 SGF | Satisfy both a class and a closed height interval | Candidate A–D |
| L5-2 CMD | Match land cover and relative canopy structure | Upper or lower candidate |
| L5-3 OSP | Optimize openness and shelter subject to water constraints | Site A–C |

### Reference rules

- [L1 point measurements](level_1_ground_truth.md)
- [L2 region statistics](level_2_ground_truth.md)
- [L3 scene structure](level_3_ground_truth.md)
- [L4 cross-modal matching](level_4_ground_truth.md)
- [L5 joint decisions](level_5_ground_truth.md)

The [construction guide](construction.md) describes data preparation. The [evaluation guide](evaluation.md) and [tool reference](tool_reference.md) cover inference and measurement access. Use the released question IDs and final answers for scoring.

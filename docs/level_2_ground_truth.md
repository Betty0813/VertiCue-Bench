# L2 · Region statistics

[gt_l2_build.py](../scripts/gt_l2_build.py) defines the four region tasks. Map each box to the registered height raster and use valid pixels. Coordinates follow the [tool conventions](tool_reference.md).

- **L2-1 CT** uses the statistic named in the question. The mean-height cut points are 2, 5 and 10 m. The median-height cut points are 1, 2 and 5 m. Each scheme has four bins.
- **L2-2 TCE** divides the number of valid pixels strictly above the stated threshold by the valid pixel count. The coverage bins have cut points at 25%, 50% and 75%.
- **L2-3 PL** identifies the quadrant of the maximum height inside the selected box. The quadrant labels are upper left, upper right, lower left and lower right in image coordinates.
- **L2-4 STC** compares regions A and B using the requested statistic, which may be the mean, median, variance or fraction above a threshold. Use the comparison direction specified by the question.

The functions `build_l2_1` through `build_l2_4` apply the task filters. Preserve the sampled boxes, statistic name and any threshold when rendering another view.

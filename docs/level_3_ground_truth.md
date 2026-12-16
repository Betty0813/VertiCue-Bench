# L3 · Scene structure

[gt_l3_build.py](../scripts/gt_l3_build.py) defines these tasks over the valid scene extent. Keep the full scene and the original image orientation.

- **L3-1 DSL** locates the dominant instance of a specified structure. The builder considers high patches, low gaps, peak clusters, high-variability regions and flat low-relief regions. It determines a quadrant from the spatial support of the selected component or cluster.
- **L3-2 TD** computes a profile of column means from left to right or row means from top to bottom. The fitted slope and the margin in `global_trend_slope` determine the increasing, decreasing or no-clear-change class.
- **L3-3 GSD** compares the distribution of the specified structure across quadrants. The targets include high or low pixels, local peaks, high-variability pixels and flat low-relief pixels. Use the quadrant with the largest share of the target.

The implementation specifies percentile thresholds, connectivity, the local peak and variability windows, and the selection filters. Preserve the question's definition of the target and the quadrant order. DSL uses a dominant structure, whereas GSD uses the distribution of the target across the scene.

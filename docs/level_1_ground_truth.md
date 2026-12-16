# L1 · Point measurements

Use [gt_l1_build.py](../scripts/gt_l1_build.py) with the registered height raster in meters. Read each marked location on the source grid. Use valid, finite measurements. The RGB image identifies positions. Colors in a preview are not the numerical reference.

| ID | Measurement | Reference answer |
| --- | --- | --- |
| L1-1 HC | Height at A | Choose the height bin with cut points 2, 5 and 10 m. |
| L1-2 HT | Height at A and the stated threshold | Answer the threshold judgment as worded. |
| L1-3 RHR | Heights at A, B, C and D | Return the complete order requested in the question. |
| L1-4 HDC | Absolute difference between the heights at A and B | Choose the difference bin with cut points 1, 3 and 5 m. |

The builder uses lower-inclusive, upper-exclusive bins for classification. At a cut point use the builder's bin assignment. The released option labels are abbreviated. For a scored item, use the stored reference and the original option order.

The four entry points are `build_l1_1` through `build_l1_4`. Keep the marked locations, the measured heights and the associated answer together when deriving variants.

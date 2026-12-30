# Experimental protocol

## Data and attribution

The [NASA AI4Mars catalog](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars) describes the terrain segmentation task. Curiosity navigation images are credited to NASA/JPL-Caltech. AI4Mars credits include Robert Swan, Masahiro Ono and Deegan Atha. See [Swan et al., CVPR Workshops 2021](https://doi.org/10.1109/CVPRW53098.2021.00226) and the [archived dataset record](https://doi.org/10.5281/zenodo.15995036) with its [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The exact inputs are the MSL data in the [hassanjbara/AI4MARS Parquet mirror at revision 93dbb79](https://huggingface.co/datasets/hassanjbara/AI4MARS/tree/93dbb79de6cd234799750b6129fbfb3b197582fa). Its preparation script uses the Kaggle distribution of the merged data. The archive above is a provenance reference. This run uses the mirror files listed below and makes no claim of equivalence to the full v0.6 release.

| File in the mirror's data directory | Use |
| --- | --- |
| `train-00000-of-00013.parquet` | First of 13 training shards, selected to bound compute and download cost |
| `test_min2-00000-of-00001.parquet` | Entire expert consensus split in this mirror, with at least two annotators |

[dataset.py](dataset.py) pins the full revision and file digests. This repository redistributes five resized example frames, derived annotation grids and overlays. The predictions, metrics and visual comparisons were produced for this study. No NASA affiliation or endorsement is implied.

## Separation and masking

1. Extract the eight characters immediately following `EDR_` in each test frame ID. Treat that token as a proxy for a shared rover location. This step reads identifiers only.
2. From 1,395 training records, remove 115 sharing a test token, then 275 missing labels or masks and 9 without usable pixels. This leaves 996 training frames across 532 groups. The 322 test frames occupy 89 groups, with zero token overlap. Nearby views can still share terrain across groups.
3. Downsample the 1,024 × 1,024 grayscale image to 192 × 192 with a box filter. Resize labels and auxiliary masks by nearest neighbor. Keep class IDs 0 (soil), 1 (bedrock), 2 (sand) and 3 (big rock). Ignore 255 and any pixel with a nonzero rover or range mask for training and scoring. The full camera image remains available for computing local context.
4. Sample up to 256 valid pixels per training frame, uniformly without replacement in file order using NumPy's default generator seeded with 42. The resulting 254,150 samples include 87,580 soil, 128,362 bedrock, 34,190 sand and 4,018 big rock pixels.

## Model

Each pixel has four direct features, consisting of grayscale intensity, intensity standardized within the frame (standard deviation floored at 1), Sobel gradient magnitude and normalized row coordinate. Three square windows with widths 5, 15 and 39 each add the mean intensity, intensity standard deviation, mean gradient magnitude and local contrast `(intensity - mean) / (std + 1)`. Filters reflect at the image boundary. No label or mask enters the feature vector.

A scikit-learn Extra Trees classifier fits 40 trees with maximum depth 16, minimum leaf size 12, square-root feature sampling and random seed 42. Each training sample receives weight `sqrt(largest class count / sample class count)`. Inference selects the class with the largest ensemble probability estimate. The comparison predicts the most common sampled training class everywhere.

## Scoring

The confusion matrix pools pixels across all test frames. In [evaluation.csv](results/evaluation.csv), `nij` is the count for reference class i and predicted class j. A frame with zero evaluated pixels stays in the manifest. It adds nothing to the totals.

- Accuracy is the diagonal sum divided by the total pixel count.
- Class IoU is the diagonal entry divided by the sum of the row and column minus that entry.
- Mean IoU is the unweighted average over classes with nonempty union. All four classes are present here.
- Recall and precision divide the diagonal entry by its row and column total respectively. A zero denominator gives zero.

Neighboring pixels are correlated. A frame with more annotations contributes more weight to pooled accuracy. The first shard may underrepresent other terrain or lighting conditions, and the row feature may encode camera pose. An informative follow-up would remove that feature and compare group-level performance on a separate validation split before any further test evaluation.

## Interactive examples

The exporter scans the test file in order. A scene needs at least 35% labeled coverage and at least two classes each covering 3.5% or more of the whole grid. It takes the first example of each such class combination from an unused location group, up to six examples. Five qualify under these rules. Selection is independent of prediction quality.

Each scene pairs a 512 × 512 grayscale JPEG with a 192 × 192 row-major binary grid. The three unsigned bytes per cell store reference ID, predicted ID and the maximum predicted class probability rounded to an integer percentage. Excluded cells store (255, 255, 0). The comparison JPEG overlays labels at 65% opacity. The browser renders the grids from precomputed predictions.

The demo retains labeled pixels with a rounded score at or above the slider threshold. Coverage is the retained fraction of labeled pixels. Scene accuracy is measured on that subset and is undefined if no pixels remain. Expert labels stay visible in the reference view. Scores are uncalibrated, and moving the slider leaves the published evaluation unchanged.

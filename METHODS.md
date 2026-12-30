# Experimental protocol

## Data and attribution

The [NASA AI4Mars catalog](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars) describes the terrain segmentation task. Curiosity navigation images are credited to NASA/JPL-Caltech. AI4Mars credits include Robert Swan, Masahiro Ono, and Deegan Atha. See [Swan et al., CVPR Workshops 2021](https://doi.org/10.1109/CVPRW53098.2021.00226) and the [archived dataset record](https://doi.org/10.5281/zenodo.15995036) with its [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The Extra Trees experiment uses Mars Science Laboratory (MSL) data from the [hassanjbara/AI4MARS Parquet mirror at revision 93dbb79](https://huggingface.co/datasets/hassanjbara/AI4MARS/tree/93dbb79de6cd234799750b6129fbfb3b197582fa). The mirror’s preparation script uses the merged data distributed through Kaggle. The archived release documents the dataset’s origins. I used the two mirror files listed below and have not verified that they match the corresponding data in release v0.6.

| File in the mirror's data directory | Use |
| --- | --- |
| `train-00000-of-00013.parquet` | First of 13 training files, selected to limit download size and training time |
| `test_min2-00000-of-00001.parquet` | All test images in the mirror’s `test_min2` split, with at least two experts agreeing on each labeled pixel |

[dataset.py](dataset.py) specifies the exact revision and file checksums. This repository includes five resized images, the corresponding annotation grids, and overlays. I generated the predictions, metrics, and visual comparisons for this independent study. Use of these data does not imply NASA affiliation or endorsement.

## Data split and masking

1. Extract the eight characters immediately following `EDR_` in each test frame ID. Treat that token as a proxy for a shared rover location. This step reads identifiers only.
2. Of the 1,395 training records, exclude 115 that share a location code with the test set, then 275 that lack labels or masks and 9 with no usable pixels. This leaves 996 training frames across 532 groups. The 322 test frames span 89 groups. No location code appears in both sets. Nearby views can still share terrain across groups.
3. Downsample the 1,024 × 1,024 grayscale image to 192 × 192 with a box filter. Resize labels and auxiliary masks using nearest-neighbor interpolation. Keep class IDs 0 (soil), 1 (bedrock), 2 (sand), and 3 (big rock). Exclude pixels labeled 255 and pixels with a nonzero value in either the rover or range mask from training and evaluation. The full camera image remains available for computing local context.
4. Process frames in file order. For each training frame, sample up to 256 valid pixels uniformly without replacement, using NumPy’s default random number generator with seed 42. The 254,150 sampled pixels comprise 87,580 labeled as soil, 128,362 as bedrock, 34,190 as sand, and 4,018 as large rocks.

## Model

The classifier uses 16 features per pixel. The first four are grayscale intensity, intensity standardized within the frame (with a minimum standard deviation of 1), Sobel gradient magnitude, and normalized vertical position. Square windows 5, 15, and 39 pixels wide each contribute four more features. These are the mean and standard deviation of intensity, mean gradient magnitude, and local contrast `(intensity - mean) / (std + 1)`. The filters use reflection padding at image boundaries. All features come from the image itself.

I trained 40 trees with scikit-learn’s Extra Trees classifier, a maximum depth of 16, a minimum of 12 samples per leaf, `max_features="sqrt"`, and random seed 42. Each sample’s weight is the square root of the ratio of the largest class count to the count for that sample’s class. The classifier predicts the class with the highest estimated probability across the ensemble. The baseline assigns every pixel to bedrock, the most frequent class in the training sample.

## Scoring

The confusion matrix pools pixels across all test frames. In [evaluation.csv](results/evaluation.csv), `nij` is the count for reference class i and predicted class j. The single frame with no valid pixels remains in the file and contributes zero to the totals.

- Accuracy is the diagonal sum divided by the total pixel count.
- Class IoU is the diagonal entry divided by the sum of the row and column minus that entry.
- Mean IoU is the unweighted average over classes with nonempty union. All four classes are present here.
- For recall, divide the diagonal entry by its row total. For precision, divide it by its column total. Both metrics default to zero when the denominator is zero.

Neighboring pixels are correlated. A frame with more annotations contributes more weight to pooled accuracy. The first training file may underrepresent some terrain types or lighting conditions. Vertical position may also encode camera pose. A follow-up experiment could measure the effect of removing this feature on a separate validation set, with results broken down by location group.

## Interactive examples

The exporter scans test images in file order. At least 35% of the grid must have valid labels, and at least two classes must each cover 3.5% or more of the entire grid. For each distinct combination of classes meeting that threshold, the exporter selects the first qualifying scene from a previously unused location group. It selects up to six scenes. Five met these criteria. Model performance plays no role in selection.

Each scene pairs a 512 × 512 grayscale JPEG with a 192 × 192 row-major binary grid. The three unsigned bytes per cell store the reference class ID, the predicted class ID, and the highest class probability rounded to the nearest whole percent. Excluded cells store (255, 255, 0). The comparison JPEG overlays labels at 65% opacity. The browser renders the grids from precomputed predictions.

The demo retains labeled pixels with a rounded score at or above the slider threshold. Coverage is the fraction of labeled pixels that meet the threshold. Scene accuracy is measured on that subset and is undefined if no pixels remain. Expert labels stay visible in the reference view. Scores are uncalibrated, and moving the slider leaves the published evaluation unchanged.

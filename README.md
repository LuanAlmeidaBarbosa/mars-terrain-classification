# Mars Terrain Classification

How well can we distinguish soil, bedrock, sand, and large rocks in grayscale images from the Curiosity rover?

I trained an Extra Trees classifier on 996 AI4Mars images using brightness, texture, and vertical position in the frame. Against expert annotations, the model achieved similar intersection over union (IoU) scores for soil, sand, and bedrock. **Large rocks were the hardest class to identify.** The model mistook about two-thirds of the large-rock pixels for bedrock.

[Interactive demo](https://luanalmeidabarbosa.com/mars-terrain/) · [Demo in Portuguese](https://luanalmeidabarbosa.com/pt/terreno-marciano/) · [Methods](METHODS.md) · [Results](results/report.json)

## U-Net comparison

[Open the notebook](AI4Mars-UNet.ipynb) · [View in Colab](https://colab.research.google.com/github/LuanAlmeidaBarbosa/mars-terrain-classification/blob/main/AI4Mars-UNet.ipynb)

The [U-Net experiment](UNET.md) pairs a pretrained ResNet-34 encoder with a U-Net decoder. The protocol draws training and validation images from all 13 Curiosity training files in the pinned AI4Mars mirror. Both models use the same test images and masks. I trained U-Net on 14,067 images, selected epoch 5 using 1,373 validation images, and evaluated the selected model on the same 322 test images as Extra Trees.

| Test metric | Extra Trees | U-Net |
| --- | ---: | ---: |
| Large-rock IoU (primary) | 7.36% | 10.71% |
| Large-rock precision | 8.84% | 10.98% |
| Large-rock recall | 30.51% | 81.46% |
| Mean IoU | 41.47% | 71.13% |
| Pixel accuracy | 69.12% | 95.60% |

U-Net missed 846 large-rock pixels, down from 3,171 with Extra Trees. It also produced 30,127 false positives, up from 14,349. In scene 4, U-Net identified all 2,474 large-rock pixels but incorrectly assigned the same label to 604 other pixels. This one scene contains 54.22% of the large-rock pixels in the test set.

This exploratory comparison changes both the training data and the model. It cannot isolate the effect of architecture. The sections below describe the original Extra Trees baseline.

[Run report](results/unet/report.json) · [Training and validation split](results/unet/development.csv) · [Per-frame test counts](results/unet/evaluation.csv) · [Prediction grids](results/unet/scenes/)

## Reading an Extra Trees prediction

From left to right, each strip shows the **camera image**, **expert annotations**, and **model predictions**. The overlays use orange for soil, blue for bedrock, yellow for sand, and purple for large rocks. Scoring excludes the areas that remain gray in both overlays.

![Curiosity Navcam scene 1 with expert and predicted terrain labels](results/scenes/NLB_577090033EDR_F0691858NCAM00286M1-compare.jpg)

**Scene 1.** Extra Trees correctly classified 10,625 of the 15,133 pixels evaluated. The largest labeled regions are bedrock and sand.

![Curiosity scene 4 with large rocks labeled in purple and frequent blue bedrock predictions](results/scenes/NLB_556756308EDR_F0651642NCAM00285M1-compare.jpg)

**Scene 4.** Extra Trees achieved 79.67% pixel accuracy in this scene. It correctly identified only 688 of the 2,474 pixels labeled as large rocks and classified the remaining 1,786 as bedrock. The **Reference** and **Errors** layers in the demo show where these mistakes occurred.

Adapted from Curiosity Navcam images by NASA/JPL-Caltech via AI4Mars. [Data credits and processing](METHODS.md#data-and-attribution)

## Test results

The test set contains 322 images. After masking, 321 images contributed **5,742,225 labeled pixels**. I pooled the results across all labeled pixels on a 192 × 192 grid per image, with no score threshold.

| Method | Pixel accuracy | Mean IoU |
| --- | ---: | ---: |
| Bedrock for every pixel (most common class in the training sample) | 27.37% | 6.84% |
| Extra Trees with 16 features | **69.12%** | **41.47%** |

| Terrain | Reference pixels | IoU | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Soil | 2,819,748 | 52.98% | 64.20% | 75.19% |
| Bedrock | 1,571,597 | 53.53% | 79.14% | 62.32% |
| Sand | 1,346,317 | 52.03% | 67.86% | 69.05% |
| Big rock | 4,563 | 7.36% | 30.51% | 8.84% |

Large rocks account for just 0.08% of the evaluated pixels, so errors in this class have little effect on overall accuracy. The Extra Trees experiment uses one of 13 training files and excludes images that share a location code with the test set. A direct comparison with published benchmarks would require the same data and evaluation protocol. This independent study does not establish that the model is safe for rover navigation.

## Reproduce the experiment

I tested the Extra Trees pipeline with Python 3.9.6 on macOS. It uses `curl` to download two Parquet files (about 583 MB total), verifies their SHA-256 checksums, and caches them for subsequent runs. It runs on a CPU without an API key.

```sh
git clone https://github.com/LuanAlmeidaBarbosa/mars-terrain-classification.git
cd mars-terrain-classification
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiment.py --output reproduced
diff -qr results reproduced
```

Once the dependencies are installed, the tests run offline against the results in this repository. Two runs in the same environment produced identical files. Numerical libraries and JPEG encoders can vary across platforms. If the files differ, compare the confusion matrices first.

## Audit trail

[Development guide and quality checks](CONTRIBUTING.md)

- [Data loader](dataset.py) verifies the pinned mirror files, pairs frames with labels, and applies masks.
- [Model](model.py) computes features, fits the classifier, and calculates metrics.
- [Experiment](experiment.py) separates training and test images, samples pixels, and exports the results and five demo scenes.
- [Training manifest](results/training.csv) lists the location code and sample count for each frame.
- [Per-frame results](results/evaluation.csv) include a 4 × 4 confusion matrix for each test frame.
- [Tests](tests/test_terrain.py) reconstruct the aggregate metrics and check the example masks.

**Luan Almeida Barbosa** · [Portfolio](https://luanalmeidabarbosa.com/) · [Related work on Martian sand texture](https://github.com/LuanAlmeidaBarbosa/mars-mahli-edges)

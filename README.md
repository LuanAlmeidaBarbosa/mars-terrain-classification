# Mars Terrain Classification

How much of the terrain in a grayscale Curiosity image can a classifier distinguish from local texture, brightness and position in the frame?

I trained an Extra Trees model on 996 AI4Mars frames and evaluated it on expert annotations. It distinguished soil, sand and bedrock with similar intersection over union scores. **Large rocks were the main failure case.** The model assigned two out of every three labeled large-rock pixels to bedrock.

[Interactive demo](https://luanalmeidabarbosa.com/mars-terrain/) · [Demonstração em português](https://luanalmeidabarbosa.com/pt/terreno-marciano/) · [Methods](METHODS.md) · [Results](results/report.json)

## Reading a prediction

Each strip shows the **camera image**, **expert reference** and **model prediction**, from left to right. Orange marks soil, blue bedrock, yellow sand and purple large rocks. Grayscale regions in both overlays are excluded from scoring.

![Curiosity Navcam scene 1 with expert and predicted terrain labels](results/scenes/NLB_577090033EDR_F0691858NCAM00286M1-compare.jpg)

**Scene 1.** The model classified 10,625 of 15,133 evaluated pixels correctly. The largest labeled regions are bedrock and sand.

![Curiosity scene 4 with large rocks labeled in purple and frequent blue bedrock predictions](results/scenes/NLB_556756308EDR_F0651642NCAM00285M1-compare.jpg)

**Scene 4.** Overall accuracy reaches 79.67% here, yet only 688 of 2,474 large-rock pixels are correct. The other 1,786 become bedrock. In the demo, switching between Reference and Errors makes this failure visible.

Images adapted from NASA/JPL-Caltech, Curiosity Navcam, via AI4Mars. [Data credits and processing](METHODS.md#data-and-attribution)

## Held-out results

The test split contains 322 frames. After masking, 321 contribute **5,742,225 labeled pixels**. The table pools all of them at a 192 × 192 working resolution, with no score threshold.

| Method | Pixel accuracy | Mean IoU |
| --- | ---: | ---: |
| Always predict bedrock, the most common training label | 27.37% | 6.84% |
| Extra Trees with 16 features | **69.12%** | **41.47%** |

| Terrain | Reference pixels | IoU | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Soil | 2,819,748 | 52.98% | 64.20% | 75.19% |
| Bedrock | 1,571,597 | 53.53% | 79.14% | 62.32% |
| Sand | 1,346,317 | 52.03% | 67.86% | 69.05% |
| Big rock | 4,563 | 7.36% | 30.51% | 8.84% |

Large rocks represent just 0.08% of the test pixels. Pixel accuracy alone gives little weight to this failure. The experiment uses one training shard and a custom exclusion rule, so comparisons to full-dataset benchmarks require a matching protocol. This is an independent computer vision study with no operational navigation use.

## Reproduce the experiment

Tested with Python 3.9.6 on macOS. The CPU pipeline needs curl and about 583 MB of downloaded Parquet files. It checks both files against pinned SHA-256 digests and reuses the cache on subsequent runs. No API key or GPU is required.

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

The tests run offline against the committed outputs once dependencies are installed. Two runs in the same environment produced identical files. Numerical libraries and JPEG encoders can vary by platform. Compare the confusion matrices first if bytes differ.

## Audit trail

- [Data loader](dataset.py) verifies the pinned mirror files, pairs frames with labels and applies masks.
- [Model](model.py) computes features, fits the classifier and calculates metrics.
- [Experiment](experiment.py) builds the split, samples pixels and exports the evaluation and the five web examples.
- [Training manifest](results/training.csv) records the frame, location token and sample count.
- [Per-frame results](results/evaluation.csv) include all 16 confusion counts for every test frame.
- [Tests](tests/test_terrain.py) reconstruct the aggregate metrics and check the example masks.

**Luan Almeida Barbosa** · [Portfolio](https://luanalmeidabarbosa.com/) · [Related work on Martian sand texture](https://github.com/LuanAlmeidaBarbosa/mars-mahli-edges)

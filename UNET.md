# Comparing U-Net and Extra Trees on Curiosity images

Can U-Net distinguish large rocks from bedrock more reliably than Extra Trees? This protocol compares two pipelines that differ in both architecture and training data. Any difference in performance could reflect either factor or their interaction.

## Experiment design

| Decision | Extra Trees | U-Net |
| --- | --- | --- |
| Input | Grayscale Navcam image | Grayscale Navcam image replicated across three channels and normalized per channel |
| Features | 16 handcrafted features | ResNet-34 encoder initialized with ImageNet weights |
| Training source | First of 13 MSL training shards | All 13 MSL training shards |
| Supervision | Up to 256 labeled pixels per frame | All eligible pixels in each training frame |
| Evaluation | 322 expert-annotated images | Same images, masks, and 192 × 192 grid |
| Primary metric | Large-rock IoU | Large-rock IoU |
| Secondary metrics | Recall and precision for large rocks, mean IoU, and pixel accuracy | Same metrics |

### Data sources and splits

The U-Net protocol draws training and validation examples from the full Curiosity (MSL) training partition in the [pinned AI4Mars mirror](https://huggingface.co/datasets/hassanjbara/AI4MARS/tree/93dbb79de6cd234799750b6129fbfb3b197582fa/data). The comparison excludes images from Spirit and Opportunity. The [shard manifest](msl-shards.json) records all 13 SHA-256 digests. See [data credits and preprocessing](METHODS.md) for the version, label definitions, and masking rules.

The [preparation script](prepare_msl.py) checks the test image IDs against the published Extra Trees evaluation. It excludes unlabeled records without a location code and counts them under `missing_location`. An annotated record without an eight-character token after `EDR_` still stops the run. It excludes images that share a location code with the test set, lack annotations or masks, or have no valid pixels. For each remaining location code, the script interprets the first eight hexadecimal digits of its SHA-256 digest as an integer. If the integer is divisible by ten, all images with that code go into the validation set. The rest go into the training set. This keeps views with the same code together, although neighboring locations may still share terrain. Only training labels contribute to class weights.

### Architecture and optimization

[U-Net](unet.py) uses a ResNet-34 encoder, four decoder blocks with skip connections, and a four-class output head. Bilinear interpolation restores the 192 × 192 input grid. During training, each image and its mask have a 50% chance of being flipped horizontally together. A random multiplier between 0.9 and 1.1 scales image brightness. Validation and test images receive no augmentation.

By default, the [training script](train_unet.py) runs for five epochs with a batch size of 32, mixed precision, and random seed 42. AdamW starts at 0.0001 for the encoder and 0.001 for the decoder and output head. The learning rates decay on a cosine schedule. The objective combines weighted cross-entropy with half the mean Dice loss for classes present in the batch. Each class weight is the square root of the ratio of the largest class count to its own count, capped at four. Both terms ignore unlabeled pixels.

The script selects the checkpoint with the highest mean IoU on the validation set before evaluating it on the test set. I have already analyzed the test labels for the Extra Trees baseline, so this comparison is exploratory. A new independent test set would be needed to establish generalization.

### Why the large-rock score matters

The [baseline evaluation](results/evaluation.csv) includes 4,563 pixels labeled as large rocks across 19 frames with 13 distinct location codes. A single scene accounts for 2,474 of those pixels. The three more common classes dominate overall accuracy. For large rocks, IoU captures both missed detections and false positives. Recall and precision help distinguish the two types of error.

## Recorded run

Kaggle version 3 ran [revision 8882b1d](https://github.com/LuanAlmeidaBarbosa/mars-terrain-classification/tree/8882b1d36d852af77bca9624359fc11db7f3cf5a) on a Tesla T4. Earlier attempts stopped during preparation when the reader encountered text files in the image column. The completed run excluded three unlabeled records without location codes, 1,454 records at test locations, 1,076 other records missing labels or masks, and 157 with no valid pixels. Of 18,130 records, 14,067 entered training and 1,373 entered validation. Epoch 5 had the highest validation mIoU (80.82%). Its test mIoU was 71.13%.

The [report](results/unet/report.json) records the software versions, training history, class weights, checkpoint digest, and pooled test counts. The SHA-256 digest of the original `unet-run.zip` was `8fa387cb619aa962f4c26a6e322ba82c4e5a077bb1eeb36b29f6c9e82067c2bf`. The [unpacked results](results/unet/) omit raw images and weights. Each scene file contains interleaved reference labels, predicted labels, and rounded scores on the same grid as Extra Trees. Run `python -m unittest discover -s tests -v` to check split assignments, checkpoint selection, per-frame class counts, and the five paired scene masks. These checks do not retrain the network.

## Run the experiment

Use an environment with a CUDA-enabled GPU, internet access, `curl`, and at least 12 GB of free disk space. Before connecting, verify that the session is free and will not consume paid credits. The script does not provision cloud resources or purchase credits.

```sh
python -m pip install -r requirements-unet.txt
python -m unittest discover -s tests -v
python -u train_unet.py
```

In a hosted notebook, use the preinstalled versions of PyTorch and torchvision if they are compatible. The script records both versions. By default, it caches verified source files and resized grids in `cache/` and writes the selected checkpoint to `cache/best.pt`. Each run reuses the prepared data but initializes the encoder from ImageNet weights. Choose a new output directory with `--output` for each run and save a copy of any checkpoint you want to keep.

On completion, the default run writes `unet-run.zip`. The archive includes the training and validation assignments, training history, selected epoch, GPU model, test metrics, per-frame confusion matrices, and prediction grids for the same five scenes shown in the Extra Trees demo. The weights are stored separately. The metrics use every valid test pixel, regardless of the display threshold. Hardware and library differences can affect results.

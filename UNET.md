# Comparing U-Net and Extra Trees on Curiosity images

The question is whether a segmentation network can distinguish large rocks from bedrock more reliably than the published texture classifier. The two pipelines differ in both architecture and training data. A performance difference cannot be attributed to the architecture alone.

## Experiment design

| Decision | Extra Trees | U-Net |
| --- | --- | --- |
| Input | Grayscale Navcam image | Same grayscale image, repeated across RGB channels |
| Features | 16 handcrafted features | ResNet-34 encoder initialized with ImageNet weights |
| Training source | First of 13 MSL training shards | All 13 MSL training shards |
| Supervision | Up to 256 labeled pixels per frame | All eligible pixels in each training frame |
| Evaluation | 322 expert-annotated images | Same images, masks, and 192 × 192 grid |
| Primary endpoint | Large-rock IoU | Large-rock IoU |
| Secondary endpoints | Recall, precision, mean IoU, pixel accuracy | Same metrics |

### Data boundaries

This experiment uses the full Curiosity (MSL) training partition in the [pinned AI4Mars mirror](https://huggingface.co/datasets/hassanjbara/AI4MARS/tree/93dbb79de6cd234799750b6129fbfb3b197582fa/data). It does not include Spirit or Opportunity. The [shard manifest](msl-shards.json) records all 13 SHA-256 digests. See [data credits and preprocessing](METHODS.md) for the version, label definitions, and masking rules.

[Preparation](prepare_msl.py) checks test identifiers against the published Extra Trees evaluation, excludes matching location codes, and drops incomplete and empty examples. The first eight hexadecimal digits of the SHA-256 digest of each remaining location code determine the split. Codes whose value is divisible by ten go to validation. All other codes go to training. The split keeps related views together, although neighboring locations may still share terrain. Only training labels contribute to class weights.

### Architecture and optimization

[U-Net](unet.py) uses a ResNet-34 encoder, four decoder blocks with skip connections, and a four-class output head. Bilinear interpolation restores the original grid. Horizontal flips preserve image–mask alignment. Random brightness scaling ranges from 0.9 to 1.1. Validation and test images receive no augmentation.

[Training](train_unet.py) runs for five epochs with batches of 32, mixed precision, and seed 42. AdamW starts at 0.0001 for the encoder and 0.001 for the decoder and output head. The learning rates decay on a cosine schedule. The objective combines weighted cross-entropy with half the mean Dice loss for classes present in the batch. Each class weight is the square root of the ratio of the largest class count to its own count, capped at four. Both terms ignore unlabeled pixels.

The checkpoint with the highest validation mean IoU is selected before evaluation. The test labels were previously analyzed for the Extra Trees baseline, so the comparison is exploratory. A new independent test set would be needed to establish generalization.

### Why the large-rock score matters

The [baseline evaluation](results/evaluation.csv) contains 4,563 large-rock pixels in 19 frames from 13 location codes. A single scene accounts for 2,474 of these pixels. Both missed rocks and false detections matter. For this reason, the comparison reports large-rock IoU alongside recall and precision. Pixel accuracy is dominated by the three more common classes.

## Reproduction

Use a CUDA environment with internet access, curl, and at least 12 GB of free disk space. Check the provider's billing settings before connecting. GPU availability alone does not establish that a session is free. The script does not provision cloud resources or purchase credits.

```sh
python -m pip install -r requirements-unet.txt
python -m unittest discover -s tests -v
python -u train_unet.py
```

On hosted notebooks with a compatible PyTorch and torchvision installation, use the supplied runtime packages. The run records the versions. The default cache stores verified source files, resized grids, and the selected weights in `cache/best.pt`. Repeating the command reuses prepared shards. Training starts from the pretrained encoder each time. Choose a fresh output directory for a new run.

The results archive `unet-run.zip` contains the development split, training history, selected epoch, GPU model, test metrics, per-frame confusion counts, and five prediction grids for the same scenes as the baseline. The weights are separate. Reported scores use every valid test pixel before any display threshold. Hardware and library differences can affect results.

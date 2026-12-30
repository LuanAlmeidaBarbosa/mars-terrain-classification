# Contributing to the terrain study

This repository contains two experiments with a shared evaluation protocol. Keep the published Extra Trees outputs intact when adding a new model.

## Before changing the pipeline

- Read [the baseline methods](METHODS.md) and [the U-Net protocol](UNET.md). A change to the reference masks, resize operation, class order, or location split changes which comparisons are valid.
- Keep source images, dataset caches, runtime credentials, and checkpoint files out of Git. Pin any new dataset revision and record how to verify it.
- Use English for source code, notebooks, documentation, and issue descriptions. Document the intent of a decision where it is made. For array operations, specify layout, units, valid labels, and ignored values where a reader could reasonably misinterpret them.
- Include a small regression test for a bug fix. A useful test checks an invariant, such as an ignored pixel contributing zero gradient or a location appearing on only one side of the split.

## Local checks

Use Python 3.11 in an isolated environment. Install the baseline dependencies for the offline checks or the U-Net dependencies to include the neural tests.

```sh
python -m pip install -r requirements-unet.txt
python -m pip install ruff nbformat
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -c "import nbformat as nb; nb.validate(nb.read('AI4Mars-UNet.ipynb', as_version=4))"
```

The neural tests use randomly initialized weights and synthetic inputs. They require no GPU, internet access, or pretrained weights once dependencies are installed. The end-to-end experiment is separate and downloads the data and pretrained encoder.

## Reporting an experiment

Record the code revision, data manifest, exclusions, random seed, hardware, package versions, and checkpoint selection rule. Include the per-frame confusion counts so readers can reconstruct every metric. Explain changes in both false positives and missed detections. Distinguish a local integration check from a completed run on the expert test set. Never replace a missing metric with a target value.

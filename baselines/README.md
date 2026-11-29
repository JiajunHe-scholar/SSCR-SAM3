# Publicly pretrained transfer baselines

This directory reproduces the Deepflood transfer comparisons with the published river-water U-Net checkpoint and Google's ADE20K DeepLabV3+ checkpoint. Both models use fixed public weights. There is no training or fine-tuning stage, and target labels are used only to validate inputs and compute evaluation metrics.

The commands below evaluate the 1040 Deepflood images reported in the manuscript. The original adapters retain optional support for other archived datasets, but those datasets are not needed for this reproduction. Use `--datasets deepflood --skip-cvfd` with the convenience launcher.

## Inputs and dependencies

Obtain the original Deepflood archive from the Urban Flood Image Dataset record:
<https://www.hydroshare.org/resource/24866122a6ee456c8f7c80aa87a9abcb/>.

`--data-root` must name a directory containing `Deepflood.zip` or an extracted `Deepflood/` directory. The expected original paths include `Deepflood/image/Flood_1.jpg` and `Deepflood/mask/Flood_1.png`. The preparer verifies the pinned image and label hashes in `configs/expected_public_samples.json`. It accepts the original RGB 0/1 labels only after verifying that all three channels agree; it preserves the original 512 × 384 grid.

The full dataset and model weights are external and are not bundled. The model download helpers reuse verified local checkpoints when available.

| Task | Dependencies |
| --- | --- |
| Data preparation, validation, result aggregation | Python 3.10 or newer, NumPy, Pillow |
| U-Net inference | PyTorch, torchvision, OpenCV, NumPy, Pillow |
| DeepLab inference | TensorFlow 2.18.0, NumPy 2.0.2, Pillow 11.3.0 |

The archived CPU acceptance environment for the U-Net adapter used PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, OpenCV 4.12.0 and NumPy 2.0.2. These are a recorded compatibility reference, not a claim that the entire manuscript experiment was rerun during package preparation. Use a matching PyTorch/torchvision pair for the selected CPU or CUDA environment. Keep TensorFlow in a separate environment when its dependencies conflict with the PyTorch environment.

The data-only dependency file is `requirements-data.txt`. No SAM3 installation is needed to run these two baselines or import the provided archived SAM3 comparison records.

## 1. Prepare and validate Deepflood

Run these commands from the code package root:

```bash
python baselines/scripts/prepare_public_data.py \
  --datasets deepflood \
  --data-root /path/to/source-data \
  --output baselines/results/deepflood/data

python baselines/scripts/run_deeplab_official.py \
  --manifest baselines/results/deepflood/data/manifest_all.json \
  --validate-only

python baselines/scripts/run_unet_published.py \
  --manifest baselines/results/deepflood/data/manifest_all.json \
  --validate-only
```

The validation commands check image/label bytes, dimensions and mask encoding. They do not import TensorFlow or PyTorch, download weights, or run a model. `manifest_pilot.json` contains eight images chosen by a fixed hash of sample ID for operational checks; it is not used to select a checkpoint or configuration by accuracy.

## 2. Obtain the pinned public checkpoints

The supplied helpers download the original public releases and verify their identities:

```bash
python baselines/scripts/download_deeplab_checkpoint.py \
  --output baselines/weights/deeplabv3_xception_ade20k_train_2018_05_29.tar.gz

python baselines/scripts/download_unet_checkpoint.py \
  --output baselines/weights/DiglisLock_fold1_best.pt
```

The U-Net helper requests only the selected checkpoint member from the authors' archive using byte ranges. A server that does not honor those range requests is rejected; it does not silently download the entire archive. Alternatively, place the original files at the paths above and use the same commands to verify them.

| Model | Release | SHA-256 |
| --- | --- | --- |
| U-Net | `DiglisLock_fold1_best.pt`, <https://doi.org/10.5281/zenodo.18758987> | `2c8e2d27c7eecf03f7425532865d6adde923dce355be1d7850165c5266fe252c` |
| DeepLabV3+ | `deeplabv3_xception_ade20k_train_2018_05_29.tar.gz`, Google's model zoo | `519adbefa0604977065b040351146ab460664435649c8c32867a34f17e8e2b9c` |

The U-Net author's code commit is `cb8c337f2bd08767b9b19709e1283130a1550a65`. The copied upstream inference source and license are in `third_party/unet_author/`; its `source_manifest.json` records the original file hashes. No upstream inference file has been changed during packaging.

Google's model documentation: <https://github.com/tensorflow/models/blob/master/research/deeplab/g3doc/model_zoo.md>.

## 3. Run the two fixed baselines

These examples request CPU explicitly. Remove `--cpu` to use the adapter's CUDA path after configuring a compatible GPU environment. Use an interpreter containing PyTorch, torchvision and OpenCV for U-Net, and the separate TensorFlow interpreter for DeepLab.

```bash
python baselines/scripts/run_unet_published.py \
  --manifest baselines/results/deepflood/data/manifest_all.json \
  --checkpoint baselines/weights/DiglisLock_fold1_best.pt \
  --output baselines/results/deepflood/unet \
  --cpu

/path/to/tensorflow-env/bin/python baselines/scripts/run_deeplab_official.py \
  --manifest baselines/results/deepflood/data/manifest_all.json \
  --model-tar baselines/weights/deeplabv3_xception_ade20k_train_2018_05_29.tar.gz \
  --output baselines/results/deepflood/deeplab \
  --cpu
```

The adapters record input identities, software versions, checkpoints, predictions and per-image metrics. Completed images are reused only when their saved identities and output hashes still match. A changed protocol or environment requires a new output directory.

## 4. Assemble the comparison

```bash
python baselines/scripts/collect_comparison.py \
  --manifest baselines/results/deepflood/data/manifest_all.json \
  --deeplab-out baselines/results/deepflood/deeplab \
  --unet-out baselines/results/deepflood/unet \
  --output baselines/results/deepflood/comparison
```

The collector reads new baseline outputs and the supplied historical SAM3 records from `configs/sam3_existing_per_image.json`. It validates input identities before matching results. Reading these cached SAM3 records does not execute SAM3. The cache retains its original experiment scope and labels; the manuscript's current figures and main comparison tables are reproduced by the companion analysis scripts.

## Convenience launcher

The data-only check is entirely offline once the dataset is available:

```bash
python baselines/scripts/run_pretrained_baselines.py \
  --datasets deepflood \
  --data-root /path/to/source-data \
  --skip-cvfd \
  --check-only \
  --output baselines/results/deepflood-launcher
```

After the check, run the full launcher in the prepared PyTorch environment:

```bash
python baselines/scripts/run_pretrained_baselines.py \
  --datasets deepflood \
  --data-root /path/to/source-data \
  --skip-cvfd \
  --cpu \
  --output baselines/results/deepflood-launcher
```

The full launcher fetches missing public checkpoints and creates a separate TensorFlow environment under `baselines/runtime/`. It runs the fixed pilot check and then the full evaluation. It never trains a model. Use `--python /path/to/pytorch-env/bin/python` to select another PyTorch interpreter; otherwise the interpreter that starts the launcher is used. The optional legacy `--project` argument is only for an existing project containing `.venv_sam3/bin/python`.

## Protocol details retained from Supplementary Materials S3

- **U-Net:** UNetResNet with ResNet50 and GroupNorm; RGB mean `[0.381, 0.380, 0.373]`, standard deviation `[0.104, 0.103, 0.103]`; 256 × 256 patches with stride 250; three-pixel cuts at interior patch edges; Gaussian-weighted logit fusion; sigmoid followed by a threshold of 0.5. The author's unconditional `dropout2d(p=0.2)` is retained. Each image uses a seed derived from `1729:sample_id`, with one forward pass per patch and no repeated stochastic ensemble.
- **DeepLabV3+:** frozen Xception-65 ADE20K graph; input long side 513 pixels with PIL LANCZOS resizing; class maps restored by nearest-neighbor interpolation. The primary water mapping merges IDs 22, 27, 61, 110, 114 and 129. The auxiliary mapping uses ID 22 alone.
- Ground truth is never passed into model inference, used to choose a per-image model, or resized for evaluation.

A machine-readable protocol summary is in `specs/pinned_protocol.json`. The required U-Net state-dictionary shape inventory is retained as `specs/unet_state_dict_shapes.json`.

## Package verification

Packaging checks cover Python syntax, command-line help, unchanged upstream source hashes, and offline image/label validation with the two genuine Deepflood examples already present in the figure source bundle. Those checks do not substitute for a complete 1040-image model rerun. No dependencies were installed, no model weights were downloaded and no baseline model inference was performed as part of this packaging check. See `qc/packaging_validation.json` for the recorded scope.

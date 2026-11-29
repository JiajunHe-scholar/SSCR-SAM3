# SSCR-SAM3

**Water Extraction from Near-Ground and Aerial Flood Imagery through Semantic–Spatial Coordination with SAM3**

Jiajun He and Tianmin Deng  
Chongqing Jiaotong University

Repository: https://github.com/JiajunHe-scholar/SSCR-SAM3

SSCR-SAM3 is an automatic water-extraction workflow for near-ground and aerial RGB flood imagery. It uses frozen SAM3 weights and combines two fixed semantic prompts (`water` and `flood water`), candidate-driven spatial prompts, initial-foreground retention, and one conditional recovery call when the regular merged prediction is empty.

## Repository contents

- `inference/near_ground/e14/`: E14 near-ground flood-image evaluation implementation.
- `inference/near_ground/e15/`: E15 empty-output and prompt diagnostic implementation.
- `inference/near_ground/e16/`: E16 fixed prompt-screening and evaluation implementation.
- `inference/near_ground/e19/`: SAM3 default-configuration comparison.
- `inference/aerial/`: E20 FIX1 AIFloodSense aerial implementation.
- `baselines/`: public-pretrained U-Net and DeepLabV3+ transfer-baseline scripts and their upstream code notices.
- `analysis/`: scripts for reproducing archived statistics and verifying retained prediction masks.
- `archived_results/`: selected image-level records, masks, ground-truth masks, metrics, event metadata, and provenance manifests.
- `docs/`: dataset and model source information.
- `third_party/`: required third-party license materials.

The original datasets and the SAM3 checkpoint are not redistributed in this repository. Download them from their original sources and follow the terms of their respective providers.

## Main reported results

| Evaluation | SAM3 default | SSCR-SAM3 | Evaluation scope |
|---|---:|---:|---|
| Deepflood pooled water IoU | 83.91% | **88.17%** | 1,040 near-ground images |
| AIFloodSense pooled water IoU | 42.88% | **78.13%** | Official 94-image test split |
| AIFloodSense recall | 43.12% | **81.12%** | Official 94-image test split |
| AIFloodSense empty predictions | 34 | **2** | Official 94-image test split |

The Deepflood images were used during method development and evaluation; they are not an independent blind test set. The AIFloodSense results refer to the official 94-image test split. Its 68 event groups include 34 groups also represented in the training portion. Pooled IoU and mean per-image IoU are different metrics and should not be interchanged. The all-470-image AIFloodSense analysis is supplementary and does not replace the official test-split result.

## Fixed inference configuration

- SAM3 source commit: `f92a5efc4001ebfe9d050d43e61f6fb10e02d73c`
- Checkpoint SHA-256: `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`
- Processor resolution: `1008`
- Precision: BF16
- Random seed: `20261112`
- `torch.compile`: disabled
- Semantic prompts: `water` and `flood water`
- Instance confidence threshold: `0.3`
- Connected components: 8-neighbor connectivity
- Minimum component area: `max(64, ceil(1e-4 × H × W))`
- Maximum selected boxes: 5 per semantic branch
- Conditional recovery: one `water` inference at confidence `0.1` when the regular merged output is empty

The full SAM3 source repository and checkpoint must be obtained separately from [Meta's official SAM3 repository](https://github.com/facebookresearch/sam3). Use the pinned commit and checkpoint fingerprint above when reproducing the reported experiments.

## Environment

The recorded aerial E20 environment was Python 3.12.3, PyTorch 2.10.0+cu128, CUDA 12.8, and an NVIDIA RTX 3090. Inference used `torch.inference_mode()`, BF16 autocast, and `compile=False`.

CPU preparation and regression checks:

```bash
python -m pip install -r inference/requirements-cpu.txt
python inference/check_cpu.py
```

CPU statistical reproduction:

```bash
python -m pip install -r analysis/requirements.txt
python analysis/reproduce_statistics.py
python analysis/reproduce_deepflood.py
python analysis/reproduce_archived_aerial.py
```

Saved-mask verification:

```bash
python -m pip install -r analysis/requirements-masks.txt
python analysis/verify_aerial_masks.py
python analysis/verify_deepflood_masks.py
```

These analysis commands operate on the archived records and masks in this repository. They do not load SAM3 or perform new GPU inference.

## Run the aerial evaluation

Download the original AIFloodSense dataset, install the pinned SAM3 source and checkpoint, then run from the repository root:

```bash
python inference/run_aerial.py \
  --data-zip /path/to/AIFloodSense.zip \
  --sam3-repo /path/to/sam3 \
  --checkpoint /path/to/sam3.pt \
  --output /path/to/new_aerial_run \
  --subset test \
  --device cuda:0
```

The default `test` scope processes the official 94-image test split. The `smoke` and `all` subsets are available for the input/device checks and supplementary full-dataset analysis.

## Replay the near-ground experiments

The historical E14/E15/E16 chain uses Deepflood and the 35-image ancillary WebCOOS diagnostic archive. E19 supplies the SAM3 default comparison. WebCOOS is an ancillary diagnostic input, not a third main evaluation dataset.

Prepare a project directory containing the pinned SAM3 checkout, checkpoint, and the Python environment used for SAM3, then run:

```bash
python inference/run_near_ground.py \
  --deepflood-zip /path/to/Deepflood.zip \
  --webcoos-zip /path/to/WebCOOS.zip \
  --project /path/to/project \
  --output /path/to/new_near_ground_run
```

The E16 prompt-screening subset is retrospective within the 1,040-image Deepflood set; it is not an independent holdout set.

## Data sources

- Deepflood / Urban Flood Image Dataset: [HydroShare](https://www.hydroshare.org/resource/24866122a6ee456c8f7c80aa87a9abcb/)
- AIFloodSense: [Mendeley Data V1](https://doi.org/10.17632/4p4rcg8jz4.1)
- SAM3: [Meta Research](https://github.com/facebookresearch/sam3)

Dataset attribution, label decoding, and model-version details are documented in [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md). Third-party code and model components retain their original terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

If you use this implementation or its archived results, cite the associated SSCR-SAM3 manuscript and the original datasets and model. Citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## License and third-party materials

The repository includes third-party components that are governed by their own licenses. The U-Net author implementation retains its GPL-3.0-or-later license, and the included SAM3 helper excerpt is accompanied by Meta's SAM License. These terms are described in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

No blanket license is applied to all files in this repository. Please contact the authors regarding reuse of original SSCR-SAM3 code unless a separate project-level license is added.

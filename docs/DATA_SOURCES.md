# Data sources and model files

## Deepflood / Urban Flood Image Dataset

- Data resource: https://www.hydroshare.org/resource/24866122a6ee456c8f7c80aa87a9abcb/
- Dataset owner attribution: Wang, Y. (2024), Urban Flood Image Dataset, HydroShare.
- Related paper: Wang, Y.; Shen, Y.; Salahshour, B.; et al. Urban flood extent segmentation and evaluation from real-world surveillance camera images using deep convolutional neural network. Environmental Modelling & Software 2024, 173, 105939. https://doi.org/10.1016/j.envsoft.2023.105939
- The resource displays a CC BY 4.0 license.
- Main evaluation: 1040 RGB images at 512 by 384 pixels.
- The source label uses a 0/1 mask repeated in the three RGB channels. Preparation verifies that the channels agree and decodes the binary mask without resizing.
- Packaged binary reference masks are normalized copies used in the original evaluation. Their original source attribution remains applicable.

This dataset should not be confused with other satellite or inundated-vegetation datasets that use a similar DeepFlood name.

The original near-ground preparation chain also checks 35 ancillary WebCOOS image/label pairs from the same authors' data release. The recorded original archive locations are:

- Deepflood ZIP: https://www.hydroshare.org/resource/24866122a6ee456c8f7c80aa87a9abcb/data/contents/Deepflood.zip
- WebCOOS ZIP: https://www.hydroshare.org/resource/24866122a6ee456c8f7c80aa87a9abcb/data/contents/WebCOOS.zip

The original importer pins the following archive fingerprints:

| Archive | Bytes | MD5 |
| --- | ---: | --- |
| Deepflood.zip | 87372654 | `2eaaa87f8428602f45c08fa282026d6d` |
| WebCOOS.zip | 12141514 | `1de45c77fb81e24cb1c37d34278f70d1` |

The replay instructions specify the ancillary input because the original execution protocol fixes both the input and cache counts. The manuscript's main near-ground results remain those for Deepflood.

## AIFloodSense

- Data resource: https://data.mendeley.com/datasets/4p4rcg8jz4/1
- Dataset DOI: https://doi.org/10.17632/4p4rcg8jz4.1
- Authors' project page: https://sites.google.com/site/costaspanagiotakis/research/aifloodsense
- Related paper: Simantiris, G.; Bacharidis, K.; Papanikolaou, A.; Giannakakis, P.; Panagiotakis, C. AIFloodSense: A Global Aerial Imagery Dataset for Semantic Segmentation and Understanding of Flooded Environments. Remote Sensing 2026, 18(6), 938. https://doi.org/10.3390/rs18060938
- The Mendeley Data record lists CC BY 4.0.
- Official split: 376 training and 94 test images, each at 1024 by 768 pixels.
- Water ground truth is source label value 255 (Flood). Values 170 (Sky), 85 (Building), and 0 (Background) are negative for this evaluation.
- The package includes all 94 test reference masks and ten saved predictions per test image. Numeric records for all 470 images are also retained; predictions for the 376 training images are not included in this compact review archive.

## SAM3

- Source repository and checkpoint access instructions: https://github.com/facebookresearch/sam3
- Pinned source commit: `f92a5efc4001ebfe9d050d43e61f6fb10e02d73c`
- Checkpoint SHA-256: `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`
- Checkpoint size recorded in the original run: 3,450,062,241 bytes.

Follow the original model provider's access and license terms. Use the recorded checkpoint and commit when reproducing the manuscript, rather than substituting a newer model release.

## Transfer baseline weights

- U-Net public weights: https://doi.org/10.5281/zenodo.18758987
- Selected checkpoint: `DiglisLock_fold1_best.pt`
- Author-code repository: https://gitlab.com/fra-wa/pytorch_segmentation
- Author-code commit: `cb8c337f2bd08767b9b19709e1283130a1550a65`
- DeepLabV3+ official model table: https://github.com/tensorflow/models/blob/master/research/deeplab/g3doc/model_zoo.md
- Selected model: `deeplabv3_xception_ade20k_train_2018_05_29.tar.gz`

Exact preprocessing, class mapping, checkpoint fingerprints, and commands are documented in `baselines/README.md` and the manuscript supplement.

## Provenance

`archived_results/*/SOURCE_MANIFEST.json` records the original ZIP member for each retained file. Binary masks are copied unchanged. Selected CSV files are filtered to the stated evaluation scope and written as UTF-8; their numeric values are not altered.

The dataset resource pages and SAM3 repository were consulted on 2026-11-27. Direct archive locations and baseline version identifiers are retained from the recorded experiment sources. Dataset and model providers retain their original identifiers and versioning.


# Third-party notices

This repository contains original SSCR-SAM3 implementation files and selected third-party materials. Third-party components remain governed by their respective upstream terms.

## Meta SAM3

The full SAM3 source and checkpoint are obtained separately from https://github.com/facebookresearch/sam3 and remain subject to Meta's SAM License. A seven-line upstream device-placement helper excerpt is retained for CPU regression testing with its original copyright notice. The accompanying license text is included at `third_party/sam3/SAM_LICENSE.txt`.

The full SAM3 source repository and model checkpoint are not redistributed here.

## U-Net author implementation

Files under `baselines/third_party/unet_author/` originate from https://gitlab.com/fra-wa/pytorch_segmentation at commit `cb8c337f2bd08767b9b19709e1283130a1550a65`. Their original GPL-3.0-or-later license is included in that directory. These files are not relicensed as original SSCR-SAM3 code.

## Dataset materials

The retained binary reference masks and metadata are derived from the Deepflood / Urban Flood Image Dataset and AIFloodSense. The original dataset attribution and CC BY 4.0 terms remain applicable. Dataset links, related publications, and label-decoding rules are listed in `docs/DATA_SOURCES.md`.

## Project-level licensing

No blanket license is applied to all files in this repository. Third-party components retain their own licenses. For reuse of original SSCR-SAM3 code, contact the authors unless a separate project-level license is added.

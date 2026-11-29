# Inference and experiment replay

This directory contains the SSCR-SAM3 implementation used in the recorded experiments, together with explicit-path entry points for preparing data and running the evaluation. The source files are linked to the original experiment packages in `SOURCE_PROVENANCE.json`.

## Recorded environment

The aerial experiments used Python 3.12.3, PyTorch 2.10.0+cu128, CUDA 12.8 and an NVIDIA RTX 3090. SAM3 ran in inference mode with BF16 autocast and `compile=False`. The processor resolution was 1008; exported masks retained the original image dimensions.

| Component | Recorded identifier |
| --- | --- |
| SAM3 source | `facebookresearch/sam3` |
| SAM3 commit | `f92a5efc4001ebfe9d050d43e61f6fb10e02d73c` |
| Checkpoint size | 3,450,062,241 bytes |
| Checkpoint SHA-256 | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |
| Inference seed | `20261112` |

Obtain SAM3 and the checkpoint from their original distribution, follow the upstream installation instructions, and check out the recorded commit. The checkpoint and third-party source are not bundled here. GPU inference requires CUDA and BF16 support. The scripts verify the source commit, checkpoint fingerprint and selected device before processing images.

CPU preparation and regression checks require NumPy, SciPy and Pillow:

```bash
python -m pip install -r inference/requirements-cpu.txt
python inference/check_cpu.py
```

These checks exercise geometry, foreground retention, conditional recovery, device placement, label decoding, output integrity and resumption. Test fixtures are temporary synthetic arrays; their outputs are not experimental results. The release was checked on CPU. A fresh GPU run of these portable entry points has not been performed in the release environment.

## Aerial evaluation

Use the original AIFloodSense ZIP with its official split and metadata. The preparation step checks the 470 image–label pairs, maps only class value 255 to water, and preserves the official 376/94 train/test split. It does not select prompts or masks using GT.

From the package root:

```bash
python inference/run_aerial.py \
  --data-zip /path/to/AIFloodSense.zip \
  --sam3-repo /path/to/sam3 \
  --checkpoint /path/to/sam3.pt \
  --output /path/to/new_aerial_run \
  --subset test \
  --device cuda:0
```

The default `test` scope processes the 94 official test images. `--subset smoke` processes the fixed 24-image training subset used for input/device checks. `--subset all` processes those 24 images first, then the 94 test images and the remaining 352 training images. The full-data outputs are supplementary results; they do not replace the official-test analysis.

Add `--prepare-only` to prepare and validate inputs without loading the model. Add `--resume` to continue a run created by the same release and unchanged inputs. Use a new output directory when the code, data or configuration changes. The packaged historical outputs are for read-only verification and must not be used as the destination of a new run.

The run writes ten masks per image: six overall configurations and four additional branch outputs. Main outputs include `per_image.csv`, `events/`, `masks/`, `runtime.json`, `main_table.csv`, `scene_table.csv`, and the HTML summary. Existing inference components are reused when calculating logical configuration times. The `pipeline_ms` field is the sum of the defined measured components, not end-to-end latency.

## Near-ground historical replay

The Deepflood results were assembled from E14/E15 caches and E16 derivations. The default SAM3 comparison was run separately in E19. The source for each stage is included under `near_ground/`.

The historical E14/E15 execution also contains 35 WebCOOS images used for ancillary diagnostics. Their original ZIP is required to replay those stages because the original protocol checks the complete input and cache counts. WebCOOS is not a third dataset in the manuscript's main two-dataset evaluation. E16 uses the 1040 Deepflood images and does not run WebCOOS inference.

These historical scripts expect the following project layout, with paths supplied by `--project`:

- `.venv_sam3/`: the Python environment used to run the command;
- `third_party/sam3/`: a clean checkout at the recorded commit;
- `checkpoints/sam3/sam3.pt`: the recorded checkpoint;
- `configs/sam3_commit.txt`: a text file containing the recorded commit and a newline.

Run the command with that project's interpreter:

```bash
/path/to/project/.venv_sam3/bin/python inference/run_near_ground.py \
  --deepflood-zip /path/to/Deepflood.zip \
  --webcoos-zip /path/to/WebCOOS.zip \
  --project /path/to/project \
  --output /path/to/new_near_ground_run
```

The entry point imports the original labels, runs E14, runs E15 diagnostics, creates the E16 comparisons and recovery outputs, and runs the E19 default comparison on Deepflood. It creates a fresh cache chain under the specified output directory; earlier experiment caches are not required. Add `--resume` to continue the same chain after an interruption.

E16 includes the retrospective 120-image prompt comparison and the low-confidence controls described in the supplement. Its additional prompt candidates are diagnostic comparisons. SSCR-SAM3 itself uses only the fixed `water` and `flood water` prompts. The retrospective subset is part of the already evaluated 1040-image dataset and is not an independent holdout set.

## Fixed method

Each regular branch uses an instance confidence threshold of 0.3. Connected components use 8-neighbor connectivity and a minimum area of `max(64, ceil(1e-4 * H * W))`. Up to five tight boxes per branch are selected in deterministic order and supplied together on the full image. Spatial results are merged with the initial text mask. The two branches are then merged. Only an empty merged output triggers one additional `water` call at confidence 0.1.

The default comparison uses the official processor's `water` prompt and default confidence threshold of 0.5. GT is used for input checks and evaluation after prediction, never to choose prompts, boxes or recovery conditions.

## Source changes

The original algorithm, thresholds, masks, label conventions and evaluation functions were retained. Five entry scripts had their original machine-specific default project directory replaced with the current working directory; the documented commands supply explicit paths. `run_aerial.py` and `run_near_ground.py` coordinate the existing stage scripts without replacing their inference functions. Their output identities are distinct from historical runs because release source hashes differ.

`SOURCE_PROVENANCE.json` records hashes and the exact source files. The included SAM3 device-helper excerpt is used only by a regression test and retains its original copyright notice. Real inference imports SAM3 from the separately supplied checkout.

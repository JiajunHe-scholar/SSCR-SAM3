# Reproduce the reported statistics and verify saved masks

This component recalculates the reported Deepflood and AIFloodSense results from the saved execution records. It also verifies the supplied prediction masks against their binary references and rebuilds Figures 3, 4, 6, and 7. These operations run on a CPU and do not load a model checkpoint.

The aerial figure inputs cover the 94 official test images. The six overall configurations contribute 564 image–configuration records. Event labels identify 68 flood-event groups. The ten original figure CSV files are preserved byte for byte in `data/`; their checksums and source names are recorded in `INPUT_PROVENANCE.json`. The additional Deepflood inputs are filtered from the original experiment archives, with row filters and checksums recorded in `data/deepflood/PROVENANCE.json`.

## Run the analysis

From the repository root:

```bash
python -m pip install -r analysis/requirements.txt
python analysis/reproduce_statistics.py
```

The script writes CSV summaries and `verification_report.json` to `analysis/results/statistics/`. It checks the recalculated values against the accompanying figure-source summaries and stops if an inconsistency is found.

For a different output location:

```bash
python analysis/reproduce_statistics.py --output-dir results/statistics
```

The supplied results were checked with Python 3.12, NumPy 2.3.5, and pandas 2.2.3. Installation does not require PyTorch or a GPU.

## Deepflood and additional aerial tables

```bash
python analysis/reproduce_deepflood.py
python analysis/reproduce_archived_aerial.py
```

`reproduce_deepflood.py` recomputes all 11 configurations in Table 3, including the U-Net and DeepLabV3+ public-weight transfer results. It verifies the rounded table entries against the manuscript. It also summarizes the 18 prompts on the retrospective 120-image subset and checks that this subset is disjoint from the dataset authors' 208-image list. Both subsets belong to the same full set of 1040 images.

`reproduce_archived_aerial.py` reads the saved results in `archived_results/aifloodsense/`. It reproduces all seven comparisons in Table 5, Tables S3–S5, the spatial and recovery bootstrap intervals, and the 93-image sensitivity result obtained after excluding `aiflood_468`. The 376-image training-portion results remain descriptive; they do not constitute a second independent test set.

The outputs are written to `analysis/results/deepflood/` and `analysis/results/aerial_supplementary/`, respectively. Undefined precision is left blank when a prediction contains no foreground pixels. The original counts and source method identifiers are retained in the output tables.

## Verify the saved masks

```bash
python -m pip install -r analysis/requirements-masks.txt
python analysis/verify_aerial_masks.py
python analysis/verify_deepflood_masks.py
```

The aerial verifier checks all 940 supplied test-set predictions against the 94 binary references. It checks archived file hashes, recalculates TP, FP, FN, and TN, and verifies the text unions and foreground-retention unions directly from the decoded masks. For the 88 images with nonempty regular unions, it also verifies that the final output equals that regular union.

The Deepflood verifier checks the 1040 default-configuration predictions and 1040 SSCR-SAM3 predictions against their 1040 binary references. It verifies the decoded Boolean GT fingerprints recorded in E19 and recalculates the confusion counts.

Both commands accept `--archive-root` and `--output-dir` for custom paths. The aerial verifier can alternatively read the original E20 FIX1 feedback archive using `--zip PATH`. Its default input is `archived_results/aifloodsense/test94/`; the Deepflood verifier's default input is `archived_results/deepflood/`.

## Rebuild the statistical figures

```bash
python -m pip install -r analysis/requirements-figures.txt
python analysis/build_stat_figures.py
```

This command writes the four combined figures and their eight individual panels to `analysis/results/figures/`. Each is exported as an SVG, a 600 dpi PNG, and a smaller preview. The SVG labels remain editable text. The plotting script also recalculates the reported checks before drawing the figures.

To place regenerated figures alongside the other figure outputs:

```bash
python analysis/build_stat_figures.py --output-dir figures/generated/statistical
```

The recorded observations are plotted without interpolation. Deterministic jitter separates overlapping points; it does not change their measured values. Figures 1, 2, and 5 are handled by the separate `figures/` component.

## What is recalculated

| Output | Contents |
| --- | --- |
| `aerial_test_metrics.csv` | Pooled IoU, precision, recall, and F1; mean per-image IoU; empty predictions; and mean component time for the six configurations |
| `figure3_paired_gains.csv` | Per-image IoU changes and improvement categories |
| `figure3_cluster_bootstrap.csv` | Three mean paired gains and their event-cluster bootstrap intervals |
| `figure4_pixel_partitions.csv` | Shared and exclusive TP/FP counts for the two text prompts |
| `figure4_pixel_composition.csv` | Aggregate shares of shared and exclusive TP/FP pixels |
| `figure4_exceedance_curves.csv` | Fraction of images meeting each exclusive-water coverage threshold |
| `figure6_group_statistics.csv` | Pooled and per-image statistics for scene and water-area groups |
| `figure6_image_groups.csv` | Image identifiers and group labels used in Figure 6 |
| `figure7_distribution_summary.csv` | Minimum, quartiles, median, and maximum of per-image IoU and recorded component time |

### Metrics

Pooled IoU is calculated after summing TP, FP, and FN across the selected images:

```text
pooled IoU = sum(TP) / [sum(TP) + sum(FP) + sum(FN)]
```

Mean per-image IoU is the arithmetic mean of the 94 individual IoUs. The two quantities describe different aggregations and are reported separately. An empty prediction has zero IoU when the reference image contains water.

The times are the archived inference-component aggregates, including the components defined in the manuscript. They are not end-to-end wall-clock times. Re-running this analysis does not measure inference speed on the current computer.

### Paired event-bootstrap intervals

The script samples 68 event groups with replacement for each of 2,000 replicates, retains every image within each sampled group, and computes the arithmetic mean of the sampled image-level paired differences. Images receive equal weight within the resulting collection. This is not a mean of event-level means.

The event keys are sorted. `numpy.random.default_rng(20261119)` is reinitialized for each comparison. The confidence limits are the 2.5th and 97.5th percentiles of the bootstrap distribution.

### Semantic partitions and coverage

Shared and exclusive TP/FP counts follow from the two text-branch counts and their union by inclusion–exclusion. This check verifies the recorded counts; it does not inspect the spatial arrangement of every prediction mask.

Coverage means the percentage of ground-truth water pixels recovered exclusively by one prompt. The threshold rule is greater than or equal to the stated threshold. Some curve thresholds equal an observed percentage; a tolerance of `1e-12` percentage points resolves equality after a CSV decimal round trip. This tolerance does not change the reported 1% coverage counts.

### Distribution plots

Quartiles use NumPy's linear percentile convention. Whiskers span the minimum and maximum, as stated in the figure caption. The pooled IoU markers and mean-time markers are calculated independently of the boxplot median.

## Input files

| File | Rows | Purpose |
| --- | ---: | --- |
| `Fig7_source_per_image.csv` | 564 | Per-image counts, IoU, and component time for six configurations |
| `Fig7_source_points.csv` | 6 | Recorded configuration-level summaries used as crosschecks |
| `source_test_94_counts.csv` | 470 | Five configurations with pixel counts and event labels |
| `Fig3_Paired_Per_Image.csv` | 94 | Recorded paired gains and categories |
| `Fig3_Event_Cluster_CI.csv` | 3 | Recorded bootstrap settings and intervals |
| `Fig4_Pixel_Partition_By_Image.csv` | 94 | Recorded semantic pixel partitions |
| `Fig4_Pixel_Composition.csv` | 6 | Recorded aggregate TP/FP composition |
| `Fig4_Exceedance_Curves.csv` | 178 | Recorded coverage thresholds and counts |
| `Fig6_source_paired.csv` | 94 | Scene, event, and water-area metadata |
| `Fig6_source_groups.csv` | 14 | Recorded scene and water-area group summaries |

## Verification and scope

The six overall configuration records, the five-configuration count records, and all 94 image metadata records were also compared with `run/per_image.csv` in the original E20 FIX1 execution archive. The comparison report is included as `results/statistics/original_archive_crosscheck.json`.

The supplied verification reports confirm the numerical recalculations and the mask checks described above. The aerial masks cover all ten recorded outputs per test image. The near-ground masks cover the default and complete methods; the other near-ground configurations are checked from their saved count records.

This component does not rerun model inference or measure new inference timings. It does not train the transfer baselines. The supervised comparison values attributed to the original AIFloodSense publication in Table 6 are literature results and are not rerun here. Fresh model execution requires the source datasets and checkpoints described elsewhere in the reproducibility package.

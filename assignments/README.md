# Reproduce the COMP895 final report

The commands below run from the root of a clone of this repository. The five `stage` packages and the paired-calibration experiment contain the original numerical routines. The entry points in this folder call those routines with separate output directories and compare new results with the published records.

## Check the tables first

```bash
git clone --branch main --single-branch https://github.com/Estrellas-857/COMP_895.git
cd COMP_895
python3 -m assignments.tables
```

This check uses only the Python standard library. It verifies 470 displayed numeric cells against the CSV results, including the percentage conversions and printed precision. It also checks the six population rows against the split manifests. `table_sources.csv` identifies each data cell by one-based table row, table column, CSV data row (header excluded), field, multiplier and format. The 14 LaTeX fragments are in [tables](tables/).

## Install the experiment environment

Use Linux x86-64 and Python 3.12 for the locked environment. The recorded runs used Python 3.12.3, an NVIDIA RTX 3060 with 12 GiB of memory, and the CUDA 12.8 builds of PyTorch 2.11.0 and torchvision 0.26.0. The GPU checks compare native logits, pixel counts and scientific outputs at full precision. Different GPU kernels or library builds can produce small differences at decision boundaries.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r assignments/requirements-cu128.txt
python -m pip check
sh assignments/test.sh
```

The 55 unit and regression tests work without ACDC, model weights or GPU access. They cover dataset-path resolution, data separation, temperature fitting, cutoff selection, risk curves, the frozen policy, report-table checks and the archived benchmark summaries.

Download the three model files once. The checkpoint revision is part of the experiment configuration.

```bash
hf download nvidia/segformer-b0-finetuned-cityscapes-512-1024 \
  config.json preprocessor_config.json pytorch_model.bin \
  --revision 7a91500a7086b805eeb868719ea5542a3e0bdeb3
export HF_HUB_OFFLINE=1
export ACDC_ROOT=/absolute/path/to/ACDC
export RUN_DIR="$(mktemp -d)"
```

Obtain the ACDC images and labels from ETH and unpack them as described in the [dataset instructions and manifests](data/README.md). Choose an output filesystem with at least 18 GiB of available space for a sequential replay. The threshold phase alone checks for 15 GiB. `RUN_DIR` is outside the checkout so generated arrays and Figure 3 panels stay local.

## Fit and evaluate

| Command from the repository root | Inputs and checks |
| --- | --- |
| `python -m assignments.global_policy fit --out "$RUN_DIR/global"` | Rebuilds native logits for 802 adverse training images. Verifies all 802 cache hashes, refits the global temperature on all valid pixels, and checks NLL and prediction invariance. |
| `python -m assignments.global_policy select --out "$RUN_DIR/global"` | Uses the frozen global temperature on the other 798 training RGBs. Recomputes each uncertainty map and the exact 80% order statistic over 1,654,732,800 pixels. A read guard enforces RGB-only selection. |
| `python -m assignments.validation` | Runs all 406 adverse validation images and 203 corresponding Normal views. Checks per-image counts, 19-class confusion matrices, NLL, ECE, raw and calibrated discrimination (AUROC and AUPRC), four uncertainty histograms, and the pooled frozen operating point. |
| `python -m assignments.paired --out "$RUN_DIR/paired"` | Refits NightPair, NormalPair and Mix on 101 matched training pairs. Evaluates five temperatures on 53 held-out pairs, checks all 45 scientific output files and regenerates Figure 2. |
| `python -m assignments.benchmark` | Recomputes the published runtime and memory summaries from the 120 recorded timings. |
| `python -m assignments.benchmark --out "$RUN_DIR/timing"` | Repeats the original RTX 3060 benchmark on 20 images, with five warm-ups per pipeline and three measured repeats. Use a new folder and run this after the other GPU jobs finish. |

Reference values for the global policy are `T = 2.124186626456894` and `tau = 0.386413580715649`. Across 406 images, baseline error is 17.8054%, accepted-pixel error is 9.8387%, and accepted valid-pixel coverage is 81.4332%. For the matched training fits, the reference temperatures are 2.807826394810903 (NightPair), 2.0051726351727726 (NormalPair) and 2.4961831786433417 (Mix).

The global phases write `fit.json` and `select.json` and release their intermediate arrays. The paired replay saves its refitted temperatures, sampled pixels, curves, tables and Figure 2. Reusing the same paired output path rechecks its caches and completed files. Keep that directory in place when resuming. A fresh output path starts a fresh run. The timing command records new observations for your host, driver and GPU load. The report's latency numbers come from the original measurement session.

The replay uses deterministic CUDA fitting and the registered CUDA validation settings. It verifies the original protocol, its amendment, source files and input manifests against their recorded hashes. Historical machine paths remain available as provenance. A new clone can regenerate the intermediate arrays from the licensed data. The [frozen policy](config/final_policy.json), [paired protocol](config/paired_protocol.json) and [validation amendment](config/validation_amendment.json) specify preprocessing, class labels, calibration precision, sampling seed, decision rule and matched-coverage checkpoints.

## Recorded verification

On December 2, 2026, a clean checkout and newly installed Linux environment passed all 55 tests. A fresh download of the pinned model matched the cached weights. The 802-image refit and 798-image cutoff selection recovered the reference values above. The paired replay regenerated all 308 native logit arrays and matched 13 scientific CSVs, 30 sampled risk curves and two sample files by SHA-256. All three report figures matched their original PNGs, including all four Figure 3 panels.

The separate RTX 3060 timing replay used the same 20 image IDs and the same 120 observations in the original order. The original and repeated baseline means were 36.619 and 30.192 ms/image. The original and repeated final-pipeline means were 86.747 and 69.201 ms/image. Peak allocations matched at 325.093 MiB and 806.808 MiB, respectively.

## Recreate the figures

```bash
python -m assignments.figure1 --out "$RUN_DIR/figures"
# The paired command above creates the second figure.
cp "$RUN_DIR/paired/risk_coverage.png" "$RUN_DIR/figures/paired_risk_coverage.png"
python -m assignments.figure3 --out "$RUN_DIR/figures"
```

Figure 1 uses the shared aggregate risk histograms and frozen cutoff. Figure 2 uses the shared-sample risk curves from the paired replay. Figure 3 reads the licensed frame `GOPR0356_frame_000363` locally, runs the frozen model before opening its labels, rebuilds the original diagnostic figure and extracts its four panels. The four PNG hashes are checked against the submitted paper. The public repository distributes the generation script. Use the PNGs in the locally prepared course report. RGB and semantic annotations come from ACDC. The prediction and error maps are computed by this project. [ACDC license](https://acdc.vision.ee.ethz.ch/license) · [ACDC citation](https://acdc.vision.ee.ethz.ch/citation)

For Overleaf, `references.bib` is a drop-in replacement for the file of the same name. It keeps the report's 12 citation keys and uses the conference project's `IEEEtran.bst`. [Download the bibliography](references.bib)

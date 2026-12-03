# Dataset and inputs

Register with ETH for ACDC, accept its license, and download `rgb_anon_trainvaltest.zip`, `gt_trainval.zip` and `gt_trainval_ref.zip`. The RGB archive includes the corresponding normal-view images. The reference annotation archive is needed for Normal/Adverse and paired calibration comparisons. [ACDC downloads](https://acdc.vision.ee.ethz.ch/download) · [License](https://acdc.vision.ee.ethz.ch/license) · [Citation](https://acdc.vision.ee.ethz.ch/citation)

Set `ACDC_ROOT` to the absolute path containing this layout. Each subfolder contains the four weather conditions.

```text
ACDC/
  rgb_anon_trainvaltest/rgb_anon/
  gt_trainval/gt/
  gt_trainval_ref/gt/
```

If an archive extracts directly to `rgb_anon/` or `gt/`, unpack it inside the corresponding wrapper directory above. The `data/ACDC/` prefix in the manifests is a logical identifier resolved through `ACDC_ROOT`.

| Population | Input list |
| --- | --- |
| 802 adverse fitting RGB/GT pairs | [Global fit](global_fit.csv) |
| 798 adverse RGBs for choosing the threshold | [Threshold selection](threshold_selection.csv) |
| 406 adverse validation RGB/GT pairs | [Adverse validation](adverse_validation.csv) |
| 203 labeled Normal/Adverse validation correspondences | [Paired baseline image IDs](paired_baseline.csv) |
| 101 Normal/Night calibration pairs and 53 validation pairs | [Fit views with hashes](paired_fit.csv) · [Validation views with hashes](paired_validation.csv) |
| 20 RGBs for the hardware benchmark | [Timing subset with hashes](../../results/stage5_final_evaluation/stage5d/test_subset.csv) |

The links point to the original tracked manifests. The segmentation model is pretrained on Cityscapes. Inference on ACDC uses the published SegFormer-B0 weights at revision `7a91500a7086b805eeb868719ea5542a3e0bdeb3`. [Model revision](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-512-1024/tree/7a91500a7086b805eeb868719ea5542a3e0bdeb3)

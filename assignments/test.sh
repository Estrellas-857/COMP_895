#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python -m unittest \
    stage1.test_layout stage1.test_dataset stage3.test_stage3b \
    stage4.test_reliability_pipeline stage4.test_stage4b stage4.test_final_reliability \
    stage5.test_risk_coverage stage5.test_dataset_access \
    experiments.paired_calibration_v1.test_metrics experiments.paired_calibration_v1.test_engine \
    experiments.paired_calibration_v1.test_evaluation experiments.paired_calibration_v1.test_report \
    assignments.test_reproduction

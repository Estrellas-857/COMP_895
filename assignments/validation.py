"""Replay the full adverse validation set and its labeled Normal/Adverse correspondences."""
from collections import Counter

import numpy as np
from PIL import Image
import torch
from experiments.paired_calibration_v1.common import read_csv
from stage1.dataset import PROJECT_ROOT, acdc_path, dataset_reference
from stage1.evaluate_condition import update_confusion_matrix
from stage1.evaluate_paired_reference import build_pairs
from stage2.evaluate_uncertainty import UncertaintyAccumulator
from stage2.evaluate_failure_detection import compute_curves
from stage3.evaluate_calibration import CalibrationAccumulator, valid_pixel_nll_sum
from stage4.reliability_pipeline import METHODS, ReliabilityPipeline
from stage4.run_final_reliability import load_final_config
from stage5.evaluate_frozen_operating_point import image_counts, metric_row
from stage5.evaluate_risk_coverage import EXPECTED

RESULTS = PROJECT_ROOT / 'results'
STAGE5 = RESULTS / 'stage5_final_evaluation'


def labels(path):
    with Image.open(path) as image:
        return np.array(image)


def check_metrics(actual, expected, fields):
    for field in fields:
        if actual[field] != float(expected[field]):
            raise ValueError(f"{field}: replay {actual[field]}, archive {expected[field]}")


@torch.inference_mode()
def main():
    config, _ = load_final_config()
    model = ReliabilityPipeline(threshold=config['threshold'], device='cuda', local_files_only=True)
    records = read_csv(STAGE5 / 'stage5a/per_image_metrics.csv')
    pooled_reference = {r['condition']: r for r in read_csv(STAGE5 / 'stage5a/stage5a_combined_summary.csv')}
    calibration_reference = {r['condition']: r for r in read_csv(RESULTS / 'stage3_calibration/stage3c/stage3c_summary/stage3c_combined_summary.csv')}
    discrimination = {r['condition']: r for r in read_csv(RESULTS / 'stage3_calibration/stage3d/stage3d_summary/stage3d_combined_summary.csv')}
    paired_reference = {r['image']: r for r in read_csv(RESULTS / 'paired_normal_vs_adverse/paired_per_image_results.csv')}
    if Counter(r['condition'] for r in records) != EXPECTED or len({r['rgb_path'] for r in records}) != 406:
        raise ValueError('Changed adverse validation manifest')
    total = Counter()
    seen_pairs = set()
    for condition, n in EXPECTED.items():
        confusion = np.zeros((19, 19), dtype=np.int64)
        paired_cm = {view: np.zeros_like(confusion) for view in ('normal', 'adverse')}
        pairs = {dataset_reference(r['adverse_rgb']): r for r in build_pairs(condition)}
        stats = {name: CalibrationAccumulator() for name in ('raw', 'calibrated')}
        hist = {(method, k): UncertaintyAccumulator() for method in METHODS for k in ('correct', 'incorrect')}
        historic_raw = {(method, label): UncertaintyAccumulator() for method in ('raw_msp', 'raw_entropy')
                      for label in ('correct', 'incorrect')}
        counts = Counter()
        for row in (r for r in records if r['condition'] == condition):
            logits = model.infer_logits(acdc_path(row['rgb_path']))
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            gt = labels(acdc_path(row['gt_path']))
            valid, correct = gt < 19, pred == gt
            # Stage 2 used a float32 softmax argmax; ties can differ from the canonical logit argmax.
            raw_correct = torch.softmax(logits, dim=1).argmax(dim=1)[0].cpu().numpy() == gt
            update_confusion_matrix(confusion, pred, gt)
            for method in METHODS:
                uncertainty, confidence = model.compute_uncertainty(logits, method)
                hist[method, 'correct'].update(uncertainty[valid & correct])
                hist[method, 'incorrect'].update(uncertainty[valid & ~correct])
                if method.startswith('raw_'):
                    historic_raw[method, 'correct'].update(uncertainty[valid & raw_correct])
                    historic_raw[method, 'incorrect'].update(uncertainty[valid & ~raw_correct])
                if method.endswith('_msp'):
                    name = method.split('_')[0]
                    scaled = logits if name == 'raw' else logits.to(torch.float64) / model.temperature
                    stats[name].update(confidence[valid], correct[valid], valid_pixel_nll_sum(scaled, gt))
                    if name == 'calibrated':
                        observed = image_counts(pred, uncertainty <= model.threshold, gt)
                        check_metrics(observed, row, observed)
                        counts.update(observed)
                    del scaled
            if row['rgb_path'] in pairs:
                pair = pairs[row['rgb_path']]
                seen_pairs.add(pair['basename'])
                update_confusion_matrix(paired_cm['adverse'], pred, gt)
                normal = model.infer_logits(pair['ref_rgb']).argmax(dim=1)[0].cpu().numpy()
                normal_gt = labels(pair['ref_gt'])
                update_confusion_matrix(paired_cm['normal'], normal, normal_gt)
                observed = {'normal_pixel_accuracy': float((normal == normal_gt)[normal_gt < 19].mean()),
                            'adverse_pixel_accuracy': float(correct[valid].mean())}
                check_metrics(observed, paired_reference[pair['basename']], observed)
        np.testing.assert_array_equal(confusion, np.load(RESULTS / f'{condition}_val/confusion_matrix.npy'))
        for view, matrix in paired_cm.items():
            np.testing.assert_array_equal(matrix, np.load(RESULTS / f'paired_normal_vs_adverse/{condition}_{view}_confusion.npy'))
        with np.load(STAGE5 / f'stage5b/condition_histograms/{condition}.npz') as reference:
            for (method, label), acc in hist.items():
                np.testing.assert_array_equal(acc.hist, reference[f'{method}_{label}_hist'])
        with np.load(RESULTS / f'stage2_uncertainty/{condition}/uncertainty_histograms.npz') as historical:
            for (method, label), acc in historic_raw.items():
                np.testing.assert_array_equal(acc.hist, historical[f"{method.removeprefix('raw_')}_{label}"])
        for method in METHODS:
            source = historic_raw if method.startswith('raw_') else hist
            curve = compute_curves(source[method, 'correct'].hist, source[method, 'incorrect'].hist)
            scores = {f'{method}_{key}': curve[key] for key in ('auroc', 'auprc')}
            check_metrics(scores, discrimination[condition], scores)
        for name, accumulator in stats.items():
            metrics, _ = accumulator.finalize(condition, n)
            observed = {f'{name}_{key}': metrics[key] for key in ('nll', 'ece')}
            check_metrics(observed, calibration_reference[condition], observed)
        check_metrics(metric_row(condition, counts, config, 0), pooled_reference[condition], ('baseline_risk', 'accepted_risk', 'valid_coverage'))
        total.update(counts)
        print(f'{condition}: {n} adverse images, {len(pairs)} pairs, counts, confusions, risk histograms, AUROC, AUPRC, NLL and ECE matched.', flush=True)
    if seen_pairs != set(paired_reference) or len(seen_pairs) != 203:
        raise ValueError('Changed baseline paired population')
    metrics = metric_row('pooled', total, config, 0)
    keys = ('baseline_risk', 'accepted_risk', 'valid_coverage')
    check_metrics(metrics, pooled_reference['pooled'], keys)
    print('All 406 adverse images and 203 reference views matched.', {k: metrics[k] for k in keys})


if __name__ == '__main__':
    torch.set_num_threads(8)
    main()

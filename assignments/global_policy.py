"""Rebuild the Stage 3 temperature and Stage 4 threshold from their disjoint training splits."""
import argparse
from contextlib import chdir
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from stage3 import fit_temperature as calibration
from stage4 import select_operating_threshold as selection
from stage4.reliability_pipeline import ReliabilityPipeline, load_rgb
from stage1.dataset import acdc_path, PROJECT_ROOT
from experiments.paired_calibration_v1.common import read_csv, read_json, sha256, write_json
import numpy as np
import torch


def fit(directory):
    source = PROJECT_ROOT / calibration.ROOT
    truth = read_json(source / 'fitted_temperature.json')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    pipeline = ReliabilityPipeline(threshold=1., device='cuda', local_files_only=True)
    # The frozen optimizer opens repo-relative manifests and cache paths. Give it its own tree.
    with chdir(directory):
        shutil.copytree(source / 'splits', calibration.ROOT / 'splits')
        for name in ['split_manifest.json', 'cache_index.csv', 'cache_metadata.json']:
            shutil.copyfile(source / name, calibration.ROOT / name)
        fit_rows = calibration.verify_splits()
        cache_rows = read_csv(calibration.ROOT / 'cache_index.csv')
        if [row['rgb_path'] for row in cache_rows] != [row['rgb_path'] for row in fit_rows]:
            raise ValueError('Cache population differs from the frozen training split')
        for index, row in enumerate(cache_rows, 1):
            rgb = acdc_path(row['rgb_path'])
            if sha256(rgb) != row['rgb_sha256']:
                raise ValueError(f'Fitting RGB changed: {rgb.name}')
            inputs = pipeline.processor(images=load_rgb(rgb), return_tensors='pt', size={'height': 512, 'width': 1024})
            with torch.inference_mode():
                native = pipeline.model(**inputs.to(pipeline.device)).logits.cpu().numpy()
            path = Path(row['cache_path'])
            if path.is_absolute() or not path.resolve().is_relative_to(directory):
                raise ValueError(f'Unexpected cache destination: {path}')
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, native, allow_pickle=False)
            if sha256(path) != row['cache_sha256']:
                raise ValueError(f'Native logits differ: {rgb.name}')
            if index % 100 == 0:
                print(f'Global fitting caches {index}/{len(cache_rows)}', flush=True)
        objective = calibration.StreamingObjective(pipeline.device)
        raw, optimum, _, _ = calibration.solve_temperature(objective)
        final = objective(optimum['beta'], phase='final_verification', check_predictions=True)
    result = dict(temperature=1 / optimum['beta'], num_calibration_images=len(cache_rows),
                  num_calibration_valid_pixels=final['num_valid_pixels'], raw_nll=raw['nll'],
                  calibrated_nll=final['nll'], prediction_changes=final['prediction_changes'])
    if any(truth[key] != value for key, value in result.items()):
        raise ValueError(f'Global refit differs from the archive: {result}')
    return result


def select(directory):
    rows = selection.load_selection()
    original = read_json(selection.ROOT / 'frozen_operating_point.json')
    reference = {r['rgb_path']: r for r in read_csv(selection.ROOT / 'cache_index.csv')}
    guard = selection.DatasetAccessGuard(rows, 'select')
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    pipeline = ReliabilityPipeline(threshold=1., device='cuda', local_files_only=True)
    paths, total = [], 0
    histogram = np.zeros(1 << selection.PREFIX_BITS, dtype=np.int64)
    for index, row in enumerate(rows, 1):
        logits = pipeline.infer_logits(acdc_path(row['rgb_path']))
        scores, _ = pipeline.compute_uncertainty(logits, 'calibrated_msp')
        path = directory / f'{index}.npy'
        np.save(path, scores, allow_pickle=False)
        if sha256(path) != reference[row['rgb_path']]['uncertainty_sha256']:
            raise ValueError(f"Selection scores differ: {row['rgb_path']}")
        paths.append(path)
        histogram += selection.float_prefix_hist(scores)
        total += scores.size
        if index % 100 == 0:
            print(f'Threshold selection {index}/{len(rows)}', flush=True)
    threshold, rank, _ = selection.exact_external_quantile(paths, total, histogram)
    audit = guard.report()
    if not audit['only_manifest_files_opened'] or audit['blocked_open_attempts']:
        raise ValueError('Unexpected selection dataset access')
    result = dict(threshold=threshold, quantile_rank_one_based=rank, num_images=len(rows), num_pixels=total,
                  gt_used_for_selection=audit['gt_opened'])
    if any(original[key] != value for key, value in result.items()):
        raise ValueError(f'Threshold replay differs from the archive: {result}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'select'])
    parser.add_argument('--out', type=Path, required=True, help='outside the checkout; stores the result and temporary arrays')
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_relative_to(PROJECT_ROOT) or PROJECT_ROOT.is_relative_to(out):
        parser.error('Choose a separate output directory outside the checkout.')
    out.mkdir(parents=True, exist_ok=True)
    free_gib = 3 if args.phase == 'fit' else 15
    if shutil.disk_usage(out).free < free_gib * 2**30:
        parser.error(f'This phase needs {free_gib} GiB of free space.')
    torch.set_num_threads(8)
    with TemporaryDirectory(prefix=args.phase + '-', dir=out) as scratch:
        result = (fit if args.phase == 'fit' else select)(Path(scratch))
    write_json(out / f'{args.phase}.json', result)
    print('Matched the archived result', result)

"""Generate the four Figure 3 panels locally from the licensed Night frame and frozen model."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from experiments.paired_calibration_v1.common import read_csv, sha256
from stage1.dataset import acdc_path, PROJECT_ROOT
from stage4.run_final_reliability import FinalReliabilityPipeline
from stage5.audit_systematic_failures import figure

CASE = PROJECT_ROOT / 'results/stage5_final_evaluation/stage5c/night_sky'
# Pillow pixel bounds in the original 3060 x 2160 Stage 5C figure (right and lower exclusive).
PANELS = {
    'rgb': ((8, 142, 944, 669), 'c704e9fba2bc5cb556a1aaa01c8b3d9e4bed23e5c2f4d8add1d0b894821a5c60'),
    'gt': ((1158, 142, 2095, 669), 'aa1b3fcd38580d9a0375c10420366986c8283c0e062f05785e5adb92a33f2994'),
    'prediction': ((2116, 142, 3052, 669), '75e36a2fd4e0aa226c0cc61b2447ea566f1010797062d139f24712515793e505'),
    'errors': ((8, 1533, 944, 2060), '5b35e6eceb7fae61939919340af1ff2bbe3411328b18998a1e3f5e9d7219b583'),
}


def generate(out):
    stored, = read_csv(CASE / 'stage5c_metrics.csv')
    pipeline = FinalReliabilityPipeline(device='cuda', local_files_only=True)
    with Image.open(acdc_path(stored['rgb_path'])) as source:
        rgb = source.convert('RGB')
    result = pipeline.predict(rgb)
    with Image.open(acdc_path(stored['gt_path'])) as source:
        gt = np.array(source)
    pred, accepted = result['segmentation'], result['reliability_mask']
    target_id = int(stored['target_trainId'])
    target = gt == target_id
    correct, missed = target & (pred == target_id), target & (pred != target_id)
    all_errors = (gt < 19) & (gt != pred)
    destinations = read_csv(CASE / 'misclassification_destinations.csv')
    np.testing.assert_array_equal(np.bincount(pred[target], minlength=19), [int(r['pixels']) for r in destinations])
    counts = dict(target_pixels=int(target.sum()), target_correct=int(correct.sum()), target_missed=int(missed.sum()),
                  missed_target_accepted=int((missed & accepted).sum()), missed_target_rejected=int((missed & ~accepted).sum()))
    if any(value != int(stored[key]) for key, value in counts.items()):
        raise ValueError(f'Figure 3 target counts differ: {counts}')
    row = dict(**counts, condition=stored['condition'], target_class=stored['target_class'], target_trainId=target_id,
               temperature=pipeline.config['temperature'], threshold=pipeline.config['threshold'],
               target_error_recall=counts['missed_target_rejected'] / counts['target_missed'],
               target_error_remaining_fraction=counts['missed_target_accepted'] / counts['target_missed'],
               whole_image_error_recall=int((all_errors & ~accepted).sum()) / int(all_errors.sum()))
    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        figure(directory, rgb, gt, result, target, correct, missed, row)
        with Image.open(directory / 'visualization.png') as montage:
            if montage.size != (3060, 2160):
                raise ValueError('Unexpected original figure dimensions')
            for name, (box, expected) in PANELS.items():
                panel = directory / f'night_sky_{name}.png'
                montage.crop(box).save(panel, dpi=(180, 180))
                if sha256(panel) != expected:
                    raise ValueError(f'{name} panel differs from the report. Check the pinned rendering environment.')
        out.mkdir(parents=True, exist_ok=True)
        for name, (_, expected) in PANELS.items():
            path = out / f'night_sky_{name}.png'
            if path.exists() and sha256(path) != expected:
                raise FileExistsError(f'Conflicting local panel: {path}')
        for name in PANELS:
            path = out / f'night_sky_{name}.png'
            if not path.exists():
                with path.open('xb') as sink:
                    sink.write((directory / path.name).read_bytes())
    print(f'{len(PANELS)} Figure 3 panels matched the submitted files.', counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='local figures directory for your private report copy')
    generate(parser.parse_args().out)

"""Recreate Figure 1 from the published all-pixel histograms and frozen operating point."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from experiments.paired_calibration_v1.common import read_csv, sha256
from stage5 import evaluate_risk_coverage as analysis


def generate(out):
    source = analysis.ROOT
    curves = {}
    with np.load(source / 'risk_coverage_curves.npz') as recorded:
        for condition in (*analysis.EXPECTED, 'pooled'):
            file = 'pooled_histograms.npz' if condition == 'pooled' else f'condition_histograms/{condition}.npz'
            with np.load(source / file) as hist:
                for method in analysis.METHODS:
                    curve = analysis.risk_coverage(hist[f'{method}_correct_hist'], hist[f'{method}_incorrect_hist'])
                    for field, array in curve.items():
                        np.testing.assert_array_equal(array, recorded[f'{condition}__{method}__{field}'])
                    curves[condition, method] = curve
    point, = [r for r in read_csv(source / 'frozen_operating_points.csv') if r['condition']=='night']
    maxrisk = max(float(c['risk'].max()) for c in curves.values())
    with TemporaryDirectory() as scratch:
        with patch.object(analysis, 'ROOT', Path(scratch)):
            analysis.plot_curve('night', curves, point, min(100, math.ceil(maxrisk*100/5)*5 + 5))
        plot = Path(scratch) / 'fig_condition_night.png'
        if sha256(plot) != sha256(source / plot.name):
            raise ValueError('Figure 1 rendering differs from the report')
        out.mkdir(parents=True, exist_ok=True)
        destination = out / 'full_night_risk_coverage.png'
        if destination.exists() and sha256(destination) != sha256(plot):
            raise FileExistsError(destination)
        if not destination.exists():
            with destination.open('xb') as sink:
                sink.write(plot.read_bytes())
    print('Figure 1 and 20 binned risk–coverage curves matched.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    generate(parser.parse_args().out)

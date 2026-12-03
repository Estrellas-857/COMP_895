"""Refit and evaluate the registered paired experiment in a separate writable directory."""
import argparse
from pathlib import Path
from unittest.mock import patch

from experiments.paired_calibration_v1 import engine, resume_after_parity_correction as correction, run
from experiments.paired_calibration_v1.common import (
    GLOBAL_T, OUTPUT_ROOT, PROJECT_ROOT, read_json, sha256,
)
from experiments.paired_calibration_v1.evaluation import evaluate
from experiments.paired_calibration_v1.report import _plot_curves, TEMPERATURE_ORDER
import torch


def verified_protocol():
    """Verify the archived scientific inputs independently of their original output location."""
    protocol = read_json(OUTPUT_ROOT / 'protocol.json')
    digest = sha256(OUTPUT_ROOT / 'protocol.json')
    if digest != read_json(OUTPUT_ROOT / 'protocol_freeze.json')['protocol_sha256']:
        raise ValueError('Frozen protocol digest mismatch')
    for group, root in [('source_hashes', PROJECT_ROOT), ('artifact_hashes', PROJECT_ROOT),
                        ('manifest_hashes', OUTPUT_ROOT)]:
        for name, expected in protocol[group].items():
            if sha256(root / name) != expected:
                raise ValueError(f'Frozen input changed: {name}')
    amendment_digest = correction.verify_amendment(digest)
    if amendment_digest != read_json(OUTPUT_ROOT / 'corrected_evaluation_start.json')['protocol_amendment_sha256']:
        raise ValueError('Validation amendment digest mismatch')
    return protocol, digest


def verify_logits(rows, archived_index):
    def hashes(records):
        return {(r['domain'], r['pair_id']): r['cache_sha256'] for r in records}
    if hashes(rows) != hashes(read_json(archived_index)['rows']):
        raise ValueError(f'Native logits differ from {archived_index.name}. Check the pinned CUDA environment.')


def replay(out):
    out = out.expanduser().resolve()
    if out.is_relative_to(PROJECT_ROOT) or PROJECT_ROOT.is_relative_to(out):
        raise ValueError('Choose a separate output directory outside the checkout.')
    protocol, digest = verified_protocol()
    torch.set_num_threads(8)
    # Original Stage 3B Night caches were local; rebuild both views from signed RGB/GT manifests.
    inputs = run.records('fit')
    for row in inputs:
        row.pop('cache_path', None)
        row.pop('cache_sha256', None)
    fit_rows = engine.cache_images(inputs, out, 'cuda', digest)
    verify_logits(fit_rows, OUTPUT_ROOT / 'cache_index_fit.json')
    fits = engine.fit_temperatures(fit_rows, out, 'cuda', digest)
    values = {'raw': 1., 'global': GLOBAL_T}
    for name, fit in fits.items():
        original = read_json(OUTPUT_ROOT / 'temperatures' / f'{name}.json')
        for key in ('temperature', 'raw_nll', 'calibrated_nll', 'converged', 'validation_used'):
            if fit[key] != original[key]:
                raise ValueError(f'{name} fit differs in {key}')
        values[name] = fit['temperature']
    # Relocate only the amendment's writable directory; keep its registered CUDA settings and checks.
    with patch.object(correction, 'CORRECTED', out / 'corrected_validation'):
        torch.use_deterministic_algorithms(False)
        val_rows = correction.corrected_cache(digest)
    verify_logits(val_rows, OUTPUT_ROOT / 'corrected_validation/cache_index_val.json')
    evaluate(val_rows, values, out, 'cuda', protocol, digest)
    reference = read_json(OUTPUT_ROOT / 'evaluation_complete.json')['output_hashes']
    scientific = {name: expected for name, expected in reference.items() if name != 'evaluation_per_image_runtime.csv'}
    for name, expected in scientific.items():
        if sha256(out / name) != expected:
            raise ValueError(f'Regenerated result differs: {name}')
    if not _plot_curves(out, TEMPERATURE_ORDER) or sha256(out / 'risk_coverage.png') != sha256(OUTPUT_ROOT / 'risk_coverage.png'):
        raise ValueError('Figure 2 rendering differs from the report')
    print('Figure 2 matched the submitted plot.')
    print(f'{len(fit_rows)} fitting views, {len(val_rows)} validation views and {len(scientific)} scientific files matched.')
    print('Fitted temperatures', {name: values[name] for name in fits})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new or resumable replay directory outside the checkout')
    replay(parser.parse_args().out)

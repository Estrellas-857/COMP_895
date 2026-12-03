"""Verify reported latency and memory summaries or repeat their RTX 3060 measurement protocol."""
import argparse
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from experiments.paired_calibration_v1.common import read_csv, sha256, write_json
from stage5 import benchmark_final_reliability as timing


def check_samples(directory):
    samples = read_csv(directory / 'runtime_per_image.csv')
    latencies = read_csv(directory / 'runtime_summary.csv')
    memory = {r['pipeline']: r for r in read_csv(directory / 'memory_summary.csv')}
    if len(samples) != 120 or len({r['image'] for r in samples}) != 20:
        raise ValueError('Expected 120 observations over 20 images')
    kinds = {'baseline', 'final_reliability'}
    if len(latencies) != 2 or {r['pipeline'] for r in latencies} != kinds or set(memory) != kinds:
        raise ValueError('Expected both benchmark pipelines')
    for record in latencies:
        kind = record['pipeline']
        subset = [r for r in samples if r['pipeline'] == kind]
        if len({(r['image'], r['repeat']) for r in subset}) != 60 or len(subset) != 60:
            raise ValueError(f'Incomplete observations for {kind}')
        stats = timing.statistics([float(r['latency_ms']) for r in subset])
        peak = max(int(r['peak_allocated_bytes']) for r in subset)
        if any(float(record[k]) != value for k, value in stats.items()) or peak != int(memory[kind]['peak_allocated_bytes']):
            raise ValueError(f'Timing or memory summary differs from observations for {kind}')
    return samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='run a fresh hardware measurement in a new directory outside the checkout')
    out = parser.parse_args().out
    archived = check_samples(timing.ROOT)
    print('Recomputed the published runtime and memory summaries from 120 recorded observations.', flush=True)
    if out:
        out = out.expanduser().resolve()
        if out.is_relative_to(timing.PROJECT) or timing.PROJECT.is_relative_to(out):
            parser.error('Choose a new directory outside the checkout.')
        out.mkdir(parents=True, exist_ok=False)
        # Bind the files in this public checkout before timing. The historical snapshot included private caches.
        tracked = subprocess.check_output(['git', '-C', str(timing.PROJECT), 'ls-files', '-z']).split(b'\x00')
        write_json(out / 'protected_files_before.json', {os.fsdecode(p): sha256(timing.PROJECT / os.fsdecode(p)) for p in tracked if p})
        with patch.object(timing, 'ROOT', out):
            timing.main()
        repeated = check_samples(out)
        identity = ('condition', 'image', 'repeat', 'pipeline', 'pair_position')
        if any(tuple(a[k] for k in identity) != tuple(b[k] for k in identity) for a, b in zip(archived, repeated)):
            raise ValueError('Benchmark subset or measurement order differs from the original')
        print('120 new observations collected in the original order.', out)

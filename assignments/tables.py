"""Check the report's 14 LaTeX tables against their published CSV results, using only Python."""
from collections import Counter
import csv
from functools import cache
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NUMERIC = re.compile(r'-?\d[\d,]*(?:\.\d+)?')


@cache
def read(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def body(path):
    tabular = path.read_text().split(r'\midrule')[-1].split(r'\bottomrule')[0]
    return [line.strip().removesuffix(r'\\').strip().split(' & ') for line in tabular.splitlines() if ' & ' in line]


def verify_tables(directory=HERE / 'tables'):
    tables = {p.stem: body(p) for p in directory.glob('*.tex')}
    coordinates = {(table, r, c) for table, rows in tables.items() for r, values in enumerate(rows, 1)
                   for c, value in enumerate(values, 1) if NUMERIC.fullmatch(value)}
    sources = read(HERE / 'table_sources.csv')
    for cell in sources:
        table, r, c = cell['table'], int(cell['table_row']), int(cell['table_column'])
        source = read(ROOT / cell['source'])[int(cell['source_row']) - 1]
        expected = format(float(source[cell['field']]) * int(cell['multiplier']), cell['format'])
        if (table, r, c) not in coordinates or tables[table][r-1][c-1] != expected:
            raise ValueError(f"{table} row {r}, column {c} should be {expected} from {cell['source']} ({cell['field']})")
        coordinates.remove((table, r, c))
    if coordinates:
        raise ValueError(f'Numeric cells without sources: {sorted(coordinates)}')

    conditions = ('fog', 'rain', 'snow', 'night')
    results = ROOT / 'results'
    paired = results / 'research_extension/paired_calibration_v1'
    split = results / 'stage3_calibration/stage3b/splits'
    expected_populations = []
    for path in (split / 'calibration_fit.csv', split / 'reliability_selection.csv',
                 results / 'stage5_final_evaluation/stage5a/per_image_metrics.csv',
                 results / 'paired_normal_vs_adverse/paired_per_image_results.csv'):
        rows = read(path)
        counts = Counter(row['condition'] for row in rows)
        expected_populations.append([len(rows)] + [counts[name] for name in conditions])
    fit = read(paired / 'fit_images.csv')
    val = read(paired / 'val_pairs.csv')
    expected_populations.extend([[len(read(paired / 'fit_pairs.csv')), sum(r['domain']=='night' for r in fit), len(fit)],
                                 [len(val), sum(r['domain'] == 'night' for r in read(paired / 'val_images.csv'))]
                                 + [sum(r['sequence_id'] == s for r in val) for s in ('GOPR0351', 'GOPR0356')]])
    actual = [[int(x) for x in re.findall(r'\d+', ' '.join(row))] for row in tables['populations']]
    if actual != expected_populations:
        raise ValueError(f'Population table differs from the frozen splits: {actual}')
    return len(tables), len(sources)


if __name__ == '__main__':
    count, cells = verify_tables()
    print(f'{count} report tables verified: {cells} numeric cells and all six population rows.')

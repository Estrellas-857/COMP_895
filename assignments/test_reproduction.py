"""Regression checks for the portable entry points, without a GPU, model or dataset."""
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from . import benchmark, paired, tables


class ReproductionTests(unittest.TestCase):
    def test_report_tables(self):
        self.assertEqual(tables.verify_tables(), (14, 470))

    def test_detects_edited_cell_and_population(self):
        for table, old, new in [('baseline', '63.793', '63.794'), ('populations', '802 adverse', '803 adverse')]:
            with self.subTest(table=table), TemporaryDirectory() as scratch:
                folder = copytree(tables.HERE / 'tables', Path(scratch) / 'tables')
                path = folder / f'{table}.tex'
                path.write_text(path.read_text().replace(old, new, 1))
                with self.assertRaises(ValueError):
                    tables.verify_tables(folder)

    def test_protocol_is_portable(self):
        protocol, digest = paired.verified_protocol()
        self.assertEqual(protocol['populations']['fit']['pairs'], 101)
        self.assertEqual(protocol['populations']['val']['pairs'], 53)
        self.assertEqual(len(digest), 64)

    def test_original_timing_samples(self):
        self.assertEqual(len(benchmark.check_samples(benchmark.timing.ROOT)), 120)

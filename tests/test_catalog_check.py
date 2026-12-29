"""Verify the comparison logic and its consistency with the two source notebooks."""

import ast
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import MagicMock, Mock


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


class Frame:
    """Small multiset fixture for the subset of Spark operations used in check_layer."""

    def __init__(self, rows, columns=("artist_id", "tracks")):
        self.rows = list(rows)
        self.columns = columns

    def select(self, *columns):
        order = [self.columns.index(c) for c in columns]
        return Frame([tuple(row[i] for i in order) for row in self.rows], columns)

    def exceptAll(self, other):
        return Frame((Counter(self.rows) - Counter(other.rows)).elements(), self.columns)

    def limit(self, n):
        return Frame(self.rows[:n], self.columns)

    def unionByName(self, other):
        return Frame(self.rows + other.rows, self.columns)

    def take(self, n):
        return self.rows[:n]


class CatalogCheckTest(unittest.TestCase):
    def setUp(self):
        self.source = (NOTEBOOKS / "16_catalog_check.py").read_text(encoding="utf8")
        tree = ast.parse(self.source)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check_layer"]
        env = {"print": Mock()}
        exec(compile(tree, "16_catalog_check.py", "exec"), env)
        self.check = env["check_layer"]

    def test_reordered_records_and_columns(self):
        self.check("Gold", Frame([("a", 2), ("b", 5)]),
                   Frame([(5, "b"), (2, "a")], ("tracks", "artist_id")))

    def test_reject_stale_missing_or_duplicated_profile(self):
        original = [("a", 2), ("b", 5)]
        for stored in [original[:1], original + original[:1], [("a", 3), ("b", 4)]]:
            with self.subTest(stored=stored), self.assertRaisesRegex(ValueError, "Gold mismatch"):
                self.check("Gold", Frame(original), Frame(stored))

    def test_simulation_hides_one_track_only_for_the_requested_run(self):
        block = self.source.split('bronze = spark.table("workspace.resonance.bronze_tracks")')[1]
        block = block.split('check_layer("Source to Bronze"')[0]
        catalog = [("track_0790445\tartist_341999",), ("track_07904450\tother",)]
        original = Frame(catalog, ("raw_line",))
        for parameter in ("true", "false"):
            f, utils = Mock(), Mock()
            utils.widgets.get.return_value = parameter
            column = MagicMock()
            f.col.return_value = column
            original.where = Mock(return_value=Frame(catalog[1:], ("raw_line",)))
            env = dict(bronze=original, F=f, dbutils=utils, print=Mock())
            exec(block, env)
            utils.widgets.text.assert_called_once_with("simulate_failure", "false")
            utils.widgets.get.assert_called_once_with("simulate_failure")
            if parameter == "true":
                column.startswith.assert_called_once_with("track_0790445\t")
                original.where.assert_called_once_with(~column.startswith.return_value)
                with self.assertRaisesRegex(ValueError, "Source to Bronze mismatch"):
                    self.check("Source to Bronze", original, env["bronze"])
            else:
                original.where.assert_not_called()
                self.check("Source to Bronze", original, env["bronze"])
            self.assertEqual(original.rows, catalog)

    def test_transformations_match_existing_notebooks(self):
        silver = (NOTEBOOKS / "02_music_catalog.py").read_text(encoding="utf8")
        gold = (NOTEBOOKS / "15_profile_benchmark.py").read_text(encoding="utf8")
        transform = silver[silver.index("def labels("):silver.index("silver_table = ")].strip()
        self.assertIn(transform.replace("clean = ", "expected_silver = "), self.source)
        self.assertIn(gold.split('GOLD_SELECT = """')[1].split('"""')[0], self.source)

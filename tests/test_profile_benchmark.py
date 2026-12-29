"""Check the benchmark locally. SQLite substitutes JSON arrays for Spark arrays."""

import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from resonance_app.catalog import PROFILE, handle

ROOT = Path(__file__).resolve().parents[1]


def portable(sql):
    # The TSV has one occurrence of each genre per track. Keep all window and join logic.
    return (sql.replace("workspace.resonance.silver_tracks", "silver")
            .replace("workspace.resonance.gold_artist_profiles", "gold")
            .replace("COUNT_IF(array_contains(instruments, 'piano'))", "COALESCE(SUM(piano), 0)")
            .replace("SELECT artist_id, explode(array_distinct(genres)) AS genre\n    FROM silver",
                     "SELECT artist_id, value AS genre FROM silver, json_each(genres)")
            .replace("SELECT explode(array_distinct(genres)) AS genre FROM tracks",
                     "SELECT value AS genre FROM tracks, json_each(genres)")
            .replace("SELECT genres, instruments", "SELECT genres, piano")
            .replace("collect_list(named_struct(", "json_group_array(json_object("))


class ProfileBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "notebooks/15_profile_benchmark.py"
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) or (
            isinstance(node, ast.Assign) and isinstance(node.value, (ast.Constant, ast.List))
        )]
        cls.definitions = compile(tree, str(path), "exec")
        env = dict(globals())
        exec(cls.definitions, env)
        cls.db = sqlite3.connect(":memory:")
        cls.addClassCleanup(cls.db.close)
        cls.db.create_function("sort_array", 1, lambda data: json.dumps(
            sorted(json.loads(data), key=lambda row: row["rank"])))
        cls.db.execute("CREATE TABLE silver (artist_id, genres, piano)")
        cls.expected = defaultdict(lambda: [0, 0, Counter()])
        records = []
        with (ROOT / "data/mtg_jamendo.tsv").open(encoding="utf8") as data:
            next(data)
            for line in data:
                fields = line.rstrip().split("\t")
                artist = fields[1]
                genres = sorted({v[8:] for v in fields[5:] if v.startswith("genre---")})
                piano = int("instrument---piano" in fields[5:])
                records.append((artist, json.dumps(genres), piano))
                profile = cls.expected[artist]
                profile[0] += 1
                profile[1] += piano
                profile[2].update(genres)
        cls.db.executemany("INSERT INTO silver VALUES (?, ?, ?)", records)
        cls.db.execute("CREATE TABLE gold AS " + portable(env["GOLD_SELECT"]))

    def setUp(self):
        def run(sql, args):
            cursor = self.db.execute(portable(sql), args)
            columns = [c[0] for c in cursor.description]
            rows = []
            for row in cursor:
                values = dict(zip(columns, row))
                if values.get("top_genres"):
                    values["top_genres"] = json.loads(values["top_genres"])
                rows.append(SimpleNamespace(**values))
            return SimpleNamespace(collect=lambda: rows)
        self.env = dict(globals(), spark=SimpleNamespace(sql=Mock(side_effect=run)))
        exec(self.definitions, self.env)

    def test_gold_all_artists(self):
        rows = self.db.execute("SELECT * FROM gold").fetchall()
        self.assertEqual(len(rows), 3565)
        self.assertEqual({r[0] for r in rows}, set(self.expected))
        self.assertEqual(sum(r[1] for r in rows), 55609)
        self.assertEqual(sum(r[2] for r in rows), 7750)
        self.assertEqual(sum(r[3] is None for r in rows), 18)
        for artist, n, piano, top in rows:
            count, piano_count, genres = self.expected[artist]
            self.assertEqual((n, piano), (count, piano_count))
            labels = [(t["genre"], t["tag_count"]) for t in json.loads(top or "[]")]
            self.assertEqual(labels, sorted(genres.items(), key=lambda x: (-x[1], x[0]))[:3])

    def test_balanced_pairs(self):
        self.env["perf_counter"] = Mock(side_effect=range(24))
        pairs = self.env["benchmark"](self.env["ARTISTS"])
        self.assertEqual(self.env["spark"].sql.call_count, 14)
        self.assertEqual([p["first"] for p in pairs], ["silver", "gold"] * 3)
        self.assertEqual([p["tracks"] for p in pairs], [29, 1, 54, 1, 6, 548])
        self.assertEqual(self.env["summarize"](pairs)["gold_faster_pairs"], 0)
        self.assertEqual(self.env["gold_profile"]("artist_000989")["top_genres"], {})
        self.assertEqual(self.env["gold_profile"]("artist_999999")["tracks"], 0)
        with self.assertRaises(ValueError):
            self.env["gold_profile"]("artist_invalid")

    def test_app_profile_for_sad_piano_selection(self):
        def query(stage, statement, **params):
            self.assertEqual(statement, PROFILE)
            sql = portable(statement).replace("to_json(named_struct(", "json_object(")
            sql = sql.replace("'genres',top_genres))", "'genres',json(top_genres))")
            return [row[0] for row in self.db.execute(sql, params)]

        db = SimpleNamespace(query=query)
        result = handle({"action": "profile", "artist": "artist_003786"}, {}, db)
        profile = result["profile"]
        self.assertEqual((profile["piano"], profile["tracks"]), (41, 68))
        self.assertEqual([(g["genre"], g["tag_count"]) for g in profile["genres"]],
                         [("easylistening", 56), ("classical", 51), ("newage", 15)])

    def test_rejects_mismatch_and_duplicate_cases(self):
        self.env["gold_profile"] = Mock(return_value={})
        with self.assertRaisesRegex(ValueError, "warm-up"):
            self.env["benchmark"](self.env["ARTISTS"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.env["benchmark"](["artist_350347"] * 2)

    def test_median_and_ratio(self):
        report = self.env["summarize"]([{"silver_s": s, "gold_s": g}
                                        for s, g in [(10, 2), (2, 3), (4, 1)]])
        self.assertEqual(report, {"silver_median_s": 4, "gold_median_s": 2,
                                  "silver_over_gold": 2, "gold_faster_pairs": 2})

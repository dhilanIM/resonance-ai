"""Offline simulation of the lesson. Databricks is needed to test Delta SQL itself."""

import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


LESSON = Path(__file__).resolve().parents[1] / "notebooks" / "18_merge_basics.py"


class MergeLessonTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.merge_counts = []
        self.env = {"spark": self, "display": Mock(), "print": Mock()}

    def createDataFrame(self, rows, schema):
        def register(name):
            self.assertIn(name, ("r18_initial", "r18_changes"))
            self.db.execute(f"DROP TABLE IF EXISTS temp.{name}")
            self.db.execute(f"CREATE TEMP TABLE {name} (track_id TEXT, mood TEXT)")
            self.db.executemany(f"INSERT INTO {name} VALUES (?, ?)", rows)

        return SimpleNamespace(createOrReplaceTempView=register)

    def sql(self, statement):
        query = " ".join(statement.split())
        if query.startswith("CREATE OR REPLACE TEMP TABLE"):
            table = query.split()[5]
            self.assertIn(table, ("r18_append", "r18_overwrite", "r18_merge"))
            self.db.execute(f"DROP TABLE IF EXISTS temp.{table}")
            query = query.replace("CREATE OR REPLACE", "CREATE")
        elif query.startswith("INSERT OVERWRITE TABLE r18_overwrite "):
            self.db.execute("DELETE FROM r18_overwrite")
            query = query.replace("INSERT OVERWRITE TABLE", "INSERT INTO")
        elif query.startswith("MERGE INTO"):
            # SQLite spells this particular two-clause MERGE as an upsert.
            self.assertEqual(query, (
                "MERGE INTO r18_merge AS target USING r18_changes AS source "
                "ON target.track_id = source.track_id "
                "WHEN MATCHED AND target.mood <> source.mood THEN UPDATE SET mood = source.mood "
                "WHEN NOT MATCHED THEN INSERT (track_id, mood) VALUES (source.track_id, source.mood)"
            ))
            self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS by_id ON r18_merge(track_id)")
            result = self.db.execute("""
                INSERT INTO r18_merge SELECT track_id, mood FROM r18_changes WHERE 1
                ON CONFLICT(track_id) DO UPDATE SET mood = excluded.mood
                WHERE r18_merge.mood <> excluded.mood
            """)
            self.merge_counts.append(result.rowcount)
            return
        return SimpleNamespace(collect=self.db.execute(query).fetchall)

    def run_lesson(self):
        with patch.dict("sys.modules", {"pandas": SimpleNamespace(DataFrame=lambda rows, **kw: rows)}):
            exec(compile(LESSON.read_text(encoding="utf-8"), str(LESSON), "exec"), self.env)

    def test_replay_and_rerun(self):
        for _ in range(2):
            self.run_lesson()
            rows = self.env["report"]
            self.assertEqual(
                [(r["strategy"], r["initial_rows"], r["first_write"], r["after_retry"],
                  r["same_after_retry"], r["correct_catalog"]) for r in rows],
                [("APPEND", 2, 4, 6, False, False), ("OVERWRITE", 2, 2, 2, True, False),
                 ("MERGE", 2, 3, 3, True, True)],
            )
            self.assertEqual(self.env["trials"]["MERGE"][1],
                             [("T01", "calm"), ("T02", "melancholic"), ("T03", "energetic")])
            self.assertNotIn(("T01", "calm"), self.env["trials"]["OVERWRITE"][1])
        self.assertEqual(self.merge_counts, [2, 0, 2, 0])

    def test_invalid_keys(self):
        self.run_lesson()
        for key in ("T01", "", " ", None):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.env["validate_ids"]([("T01", "calm"), (key, "sad")])

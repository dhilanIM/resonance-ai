"""Run the report SQL against the source metadata with SQLite array helpers."""

from pathlib import Path
import json
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]


class PianoArtistReportTest(unittest.TestCase):
    def setUp(self):
        self.code = (ROOT / "notebooks/17_piano_artist_report.py").read_text(encoding="utf8")
        self.spark = Mock()
        self.env = {"spark": self.spark, "print": Mock()}

    def test_ranking_and_denominators(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.create_function("array_contains", 2, lambda tags, tag: tag in json.loads(tags))
        db.execute("CREATE TABLE silver (track_id, artist_id, genres, instruments)")
        with (ROOT / "data/mtg_jamendo.tsv").open(encoding="utf8") as data:
            next(data)
            for line in data:
                fields = line.rstrip().split("\t")
                arrays = [json.dumps([t[len(prefix):] for t in fields[5:] if t.startswith(prefix)])
                          for prefix in ("genre---", "instrument---")]
                db.execute("INSERT INTO silver VALUES (?, ?, ?, ?)", [*fields[:2], *arrays])
        db.execute("""CREATE TABLE gold AS
                      SELECT artist_id, COUNT(*) AS track_count,
                             SUM(array_contains(instruments, 'piano')) AS piano_tracks
                      FROM silver GROUP BY artist_id""")

        def query(sql):
            sql = sql.replace("workspace.resonance.silver_tracks", "silver")
            sql = sql.replace("workspace.resonance.gold_artist_profiles", "gold")
            cursor = db.execute(sql)
            names = [c[0] for c in cursor.description]
            rows = [SimpleNamespace(**dict(zip(names, values))) for values in cursor]
            return SimpleNamespace(collect=lambda: rows)

        self.spark.sql.side_effect = query
        exec(self.code, self.env)
        rows = self.env["rows"]
        self.assertEqual([r.artist_id for r in rows], [
            "artist_341999", "artist_480114", "artist_348487", "artist_000209", "artist_367301"])
        self.assertEqual([r.matching_tracks for r in rows], [5, 3, 3, 3, 2])
        first = rows[0]
        self.assertEqual((first.piano_tracks, first.track_count, first.catalog_piano_pct), (14, 16, 87.5))
        self.assertEqual(first.example_track, "track_0790445")
        self.assertEqual((first.total_matches, first.matching_artists), (41, 29))

    def test_incomplete_report_fails_task(self):
        for records in [[], [SimpleNamespace(total_matches=40, matching_artists=29)]]:
            self.spark.sql.return_value.collect.return_value = records
            with self.assertRaisesRegex(ValueError, "41 tracks"):
                exec(self.code, self.env)

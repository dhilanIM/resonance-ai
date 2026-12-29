"""Offline checks. SQLite runs the SQL with a small array_contains adapter."""

import ast
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
BOOK = json.loads((ROOT / "notebooks/01_resonance.ipynb").read_text(encoding="utf-8"))
CELLS = {c["id"]: "".join(c["source"]) for c in BOOK["cells"] if c["cell_type"] == "code"}


def definitions():
    """Load only pure functions and literal data. Do not start Spark or call a service."""
    env = {"__name__": "offline_lab"}
    for name, source in CELLS.items():
        tree = ast.parse(source, filename=name)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.FunctionDef)) or (
                isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), env)
    return env


class LessonTest(unittest.TestCase):
    def setUp(self):
        self.lab = definitions()
        self.records = self.lab["read_sample"](self.lab["sample_csv"])
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("array_contains", 2, lambda a, v: v in json.loads(a))
        self.db.execute("CREATE TABLE resonance_tracks(track_id, artist_id, duration_s, genres, instruments, moods)")
        self.db.executemany(
            "INSERT INTO resonance_tracks VALUES (?,?,?,?,?,?)",
            [(r["track_id"], r["artist_id"], r["duration_s"], *(
                json.dumps(r[key]) for key in ("genres", "instruments", "moods")
            )) for r in self.records],
        )

    def test_sample_and_coverage(self):
        data = (ROOT / "data/piano_rock.csv").read_text(encoding="utf-8")
        self.assertEqual(self.lab["sample_csv"].strip(), data.strip())
        self.assertEqual(len({r["track_id"] for r in self.records}), 41)
        self.assertTrue(all("piano" in r["instruments"] for r in self.records))
        counts = {row[0]: tuple(row)[1:] for row in self.db.execute(self.lab["coverage_sql"])}
        self.assertEqual(counts, {"Exact tag": (5, 4), "Expanded tags": (41, 29)})

    def test_moods_and_ranking(self):
        for mood, first in [("melancholic", "track_1387752"), ("emotional", "track_0790456"),
                            ("sad", "track_0044674")]:
            rows = self.db.execute(self.lab["shortlist_sql"](mood)).fetchall()
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({r["artist_id"] for r in rows}), 3)
            self.assertEqual(rows[0]["track_id"], first)
            for row in rows:
                self.assertEqual(row["mood_match"], int(mood in json.loads(row["moods"])))
        with self.assertRaises(ValueError):
            self.lab["shortlist_sql"]("unrecognized")

    def test_optional_model(self):
        client = Mock()
        client.api_client.do.return_value = {"choices": [
            {"message": {"role": "assistant", "content": "Audition track_1387752."}},
        ]}
        prompt = self.lab["build_prompt"]("melancholic", [{"track_id": "track_1387752"}])
        self.assertIn("track_1387752", prompt)
        self.assertEqual(self.lab["ask_model"](client, "system.ai.test", prompt), "Audition track_1387752.")
        client.api_client.do.assert_called_once_with(
            "POST", "/ai-gateway/mlflow/v1/chat/completions",
            body={"model": "system.ai.test", "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 320},
        )
        client.api_client.do.return_value = {"choices": []}
        with self.assertRaises(ValueError):
            self.lab["ask_model"](client, "system.ai.test", prompt)
        dbutils = Mock()
        dbutils.widgets.get.return_value = ""
        exec(CELLS["model"], {"dbutils": dbutils})


if __name__ == "__main__":
    unittest.main()

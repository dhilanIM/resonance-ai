"""Exercise the summary and both SQL reads with a scripted model and local catalog."""

import csv
import json
import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "notebooks/20_conversation_memory.py"


class ConversationMemoryTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("array_contains", 2, lambda tags, value: value in tags.split("|"))
        self.db.execute("CREATE TABLE silver_tracks(track_id, artist_id, genres, instruments)")
        with (ROOT / "data/piano_rock.csv").open(encoding="utf-8") as source:
            self.db.executemany("INSERT INTO silver_tracks VALUES (:track_id,:artist_id,:genres,:instruments)",
                                csv.DictReader(source))
        self.db.execute("CREATE TABLE gold_artist_profiles(artist_id, top_genres)")
        self.db.execute("INSERT INTO gold_artist_profiles VALUES (?,?)",
                        ("artist_350347", json.dumps([{"genre": "alternative"}, {"genre": "rock"}])))
        self.client = Mock()
        self.chat = self.client.api_client.do
        self.output = Mock()
        self.calls = []
        self.summary = {"favorite_band": "Twenty One Pilots", "genre": "alternative rock",
                        "instrument": "Piano"}

    def sql(self, statement, args=None):
        if statement == "SELECT current_user()":
            return SimpleNamespace(first=lambda: ["offline"])
        self.calls.append(args)
        rows = self.db.execute(statement.replace("workspace.resonance.", ""), args).fetchall()
        if "gold_artist_profiles" in statement:
            data = [SimpleNamespace(top_genres=json.loads(r["top_genres"])) for r in rows]
        else:
            data = [SimpleNamespace(asDict=lambda row=r: dict(row)) for r in rows]
        return SimpleNamespace(collect=lambda: data)

    def run_book(self, text=None, finish="stop"):
        content = json.dumps(self.summary) if text is None else text
        self.chat.return_value = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
        env = {"spark": self, "print": self.output}
        with patch.dict("sys.modules", {"mlflow": Mock(trace=lambda fn: fn),
                                       "databricks.sdk": SimpleNamespace(WorkspaceClient=lambda: self.client)}):
            exec(compile(BOOK.read_text(encoding="utf8"), str(BOOK), "exec"), env)
        return env["memory"]

    def test_follow_ups_use_summary_and_real_artist_id(self):
        memory = self.run_book()
        self.chat.assert_called_once()
        self.assertEqual(self.calls, [{"tag": "alternativerock", "instrument": "piano"},
                                      {"artist_id": "artist_350347"}])
        self.assertEqual(memory["artist_id"], "artist_350347")
        self.assertEqual(set(memory), {"summary", "artist_id"})
        self.assertIn("track_1279792", str(self.output.call_args_list))
        self.assertIn("alternative, rock", str(self.output.call_args_list))
        self.client.vector_search_indexes.query_index.assert_not_called()

    def test_new_session_does_not_reuse_artist(self):
        self.run_book()
        self.db.execute("DELETE FROM silver_tracks")
        self.assertNotIn("artist_id", self.run_book())
        self.assertEqual(len(self.calls), 3)

    def test_unsupported_or_incomplete_summary_stops_before_search(self):
        for text, finish in [("bad json", "stop"), (None, "length"),
                             (json.dumps({**self.summary, "instrument": "guitar"}), "stop"),
                             (json.dumps({**self.summary, "artist_id": "artist_000001"}), "stop"),
                             (json.dumps({**self.summary, "genre": "musical style"}), "stop")]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Catalog search skipped"):
                self.run_book(text, finish)
        self.assertEqual(self.calls, [])

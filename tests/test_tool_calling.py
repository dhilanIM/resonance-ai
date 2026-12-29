"""Exercise the live notebook's routing and SQL with an offline catalog fixture."""

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


def call(artist="artist_466654", name="get_artist_profile"):
    return {"id": "call_test", "type": "function",
            "function": {"name": name, "arguments": json.dumps({"artist_id": artist})}}


class ToolCallingTest(unittest.TestCase):
    def setUp(self):
        self.spark = Mock()
        self.api = Mock()
        self.api.api_client.do.return_value = {
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call()]}}]
        }
        self.env = dict(spark=self.spark, print=Mock())
        source = (ROOT / "notebooks/13_tool_calling.py").read_text(encoding="utf8")
        setup, choose, example, self.execute, self.summarize = source.split("# COMMAND ----------")[2::2]
        with patch.dict("sys.modules", {"databricks.sdk": SimpleNamespace(WorkspaceClient=lambda: self.api)}):
            exec(setup, self.env)
            exec(choose, self.env)
            self.api.api_client.do.assert_not_called()
            exec(example, self.env)
        self.spark.sql.assert_not_called()
        self.env["calls"] = []
        exec(self.execute, self.env)
        self.run_action = self.env["execute_action"]
        self.question = self.env["question"]

    def test_request_and_query(self):
        body = self.api.api_client.do.call_args.kwargs["body"]
        self.assertEqual(body["tool_choice"], "auto")
        self.assertNotIn("silver_tracks", json.dumps(body))
        self.assertEqual(body["tools"][0]["function"]["name"], "get_artist_profile")
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE tracks_data(artist_id, genres, instruments)")
        db.create_function("array_contains", 2, lambda tags, value: value in json.loads(tags))
        with (ROOT / "data/mtg_jamendo.tsv").open(encoding="utf8") as source:
            for line in source:
                fields = line.strip().split("\t")
                if fields[1] == "artist_466654":
                    tags = [json.dumps([tag[len(prefix):] for tag in fields[5:] if tag.startswith(prefix)])
                            for prefix in ("genre---", "instrument---")]
                    db.execute("INSERT INTO tracks_data VALUES (?, ?, ?)", [fields[1], *tags])
        db.execute("INSERT INTO tracks_data VALUES ('artist_000001', '[]', '[]')")

        def run_sql(query, args):
            self.assertNotIn(args["artist_id"], query)
            sql = query.replace("workspace.resonance.silver_tracks", "tracks_data")
            sql = sql.replace("COUNT_IF(", "SUM(").replace(
                "SELECT explode(array_distinct(genres)) AS genre FROM tracks",
                "SELECT value AS genre FROM tracks, json_each(genres)")
            cur = db.execute(sql, args)
            keys = [field[0] for field in cur.description]
            rows = [SimpleNamespace(**dict(zip(keys, r))) for r in cur.fetchall()]
            return SimpleNamespace(collect=lambda: rows)

        self.spark.sql.side_effect = run_sql
        self.env["calls"] = [call()]
        exec(self.execute, self.env)
        self.assertEqual(self.env["profile"], {
            "artist_id": "artist_466654", "tracks": 5, "piano_tracks": 1,
            "top_genres": {"rock": 5, "alternative": 4, "indie": 2},
        })
        self.api.api_client.do.assert_called_once()
        self.spark.sql.assert_called_once()
        self.api.api_client.do.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": "Five tracks are tagged rock."}}]
        }
        exec(self.summarize, self.env)
        self.spark.sql.assert_called_once()
        self.assertEqual(self.api.api_client.do.call_count, 2)
        final = self.api.api_client.do.call_args.kwargs["body"]
        self.assertEqual(final["tool_choice"], "none")
        assistant, tool = final["messages"][-2:]
        self.assertEqual(assistant, {"role": "assistant", "tool_calls": [call()]})
        self.assertEqual(tool["role"], "tool")
        self.assertEqual(tool["tool_call_id"], call()["id"])
        self.assertEqual(json.loads(tool["content"]), self.env["profile"])
        self.assertEqual(self.env["get_artist_profile"]("artist_000001")["top_genres"], {})
        self.assertEqual(self.env["get_artist_profile"]("artist_999999")["tracks"], 0)

    def test_summary_avoids_empty_or_mismatched_results(self):
        exec(self.summarize, self.env)
        summarize = self.env["summarize_profile"]
        self.assertIn("skipped", summarize(self.question, [call()], {"tracks": 0}))
        profile = {"artist_id": "artist_466654", "tracks": 5}
        for calls in [[], [call("artist_000001")], [call(name="other")], [dict(call(), id="")]]:
            with self.assertRaises(ValueError):
                summarize(self.question, calls, profile)
        self.api.api_client.do.assert_called_once()
        self.spark.sql.assert_not_called()

    def test_refuse_unexpected_actions(self):
        extra = call()
        extra["function"]["arguments"] = {"artist_id": "artist_466654", "extra": 1}
        for calls in [[extra], [call(name="other")], [call(), call()], [call("artist_000001")]]:
            with self.assertRaises(ValueError):
                self.run_action(self.question, calls)
        for text in ["What is a genre?", "Compare artist_000001 and artist_466654"]:
            with self.assertRaises(ValueError):
                self.run_action(text, [call()])
        self.spark.sql.assert_not_called()

    def test_no_tool_and_truncated_response(self):
        choice = {"finish_reason": "stop", "message": {"content": "A genre describes musical style."}}
        self.api.api_client.do.return_value = {"choices": [choice]}
        question = "What is the difference between rock and alternative rock?"
        self.assertIsNone(self.run_action(question, self.env["propose_action"](question)))
        self.env["print"].assert_any_call("finish_reason:", "stop")
        self.env["print"].assert_any_call("Direct answer:", choice["message"]["content"])
        self.assertEqual(self.api.api_client.do.call_args.kwargs["body"]["tool_choice"], "auto")
        choice["finish_reason"] = "length"
        choice["message"]["tool_calls"] = [call()]
        with self.assertRaisesRegex(ValueError, "finish_reason='length'"):
            self.env["propose_action"](self.question)
        self.spark.sql.assert_not_called()

    def test_no_answer_is_not_a_valid_no_tool_decision(self):
        for choices, error in [([], "No choices"), ([{"finish_reason": "stop", "message": {}}], "No complete"),
                               ([{"finish_reason": "tool_calls", "message": {}}], "No complete"),
                               ([{"finish_reason": "other"}], "finish_reason='other'")]:
            self.api.api_client.do.return_value = {"choices": choices}
            with self.assertRaisesRegex(ValueError, error):
                self.env["propose_action"](self.question)
        self.spark.sql.assert_not_called()

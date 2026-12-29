"""Run notebook 14 with scripted chat completions, search results and Spark rows."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def answer(text, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": text}}]}


def action(name, arguments, call_id):
    call = {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}


SEARCH = action("search_tracks", {"query": "alternative rock piano"}, "s")
PROFILE = action("get_artist_profile", {"artist_id": "artist_466654"}, "p")


class MusicAgentTest(unittest.TestCase):
    def setUp(self):
        api = Mock()
        self.chat = api.api_client.do
        self.search = api.vector_search_indexes.query_index
        columns = ["track_id", "artist_id", "search_text", "score"]
        self.search.return_value = SimpleNamespace(
            manifest=SimpleNamespace(columns=[SimpleNamespace(name=c) for c in columns]),
            result=SimpleNamespace(data_array=[["track_1218785", "artist_466654",
                "Genres: alternative, indie, rock. Instruments: piano", 0.8]]))
        spark = Mock()
        spark.sql.return_value.first.return_value = ["offline"]
        spark.sql.return_value.collect.return_value = [
            SimpleNamespace(track_count=5, piano_tracks=1, genre="rock", tag_count=5)]
        self.env = {"spark": spark, "print": Mock()}
        path = Path(__file__).resolve().parents[1] / "notebooks/14_music_agent.py"
        setup, self.example = path.read_text(encoding="utf8").rsplit("# COMMAND ----------", 1)
        with patch.dict("sys.modules", {"mlflow": Mock(trace=lambda f: f),
                                       "databricks.sdk": SimpleNamespace(WorkspaceClient=lambda: api)}):
            exec(setup, self.env)
        self.agent = self.env["music_agent"]
        self.sql = spark.sql
        self.sql.reset_mock()

    def test_two_tools_then_answer(self):
        self.chat.side_effect = [SEARCH, PROFILE, answer("One of five tracks has a piano tag.")]
        exec(self.example, self.env)
        result = self.env["result"]
        self.assertEqual(list(result["evidence"]), ["search_tracks", "get_artist_profile"])
        self.assertEqual(result["model_calls"], 3)
        self.search.assert_called_once()
        self.sql.assert_called_once()
        self.assertEqual(self.sql.call_args.kwargs["args"], {"artist_id": "artist_466654"})
        bodies = [c.kwargs["body"] for c in self.chat.call_args_list]
        self.assertEqual([b["tool_choice"] for b in bodies], ["auto", "auto", "none"])
        self.assertEqual([len(b["messages"]) for b in bodies], [2, 4, 6])
        for i, tool_id in enumerate(["s", "p"], 1):
            assistant, tool = bodies[i]["messages"][-2:]
            self.assertEqual(assistant["tool_calls"][0]["id"], tool_id)
            self.assertEqual(tool["tool_call_id"], tool_id)
        self.assertNotIn("score", json.loads(bodies[1]["messages"][-1]["content"])[0])
        self.assertEqual(json.loads(bodies[2]["messages"][-1]["content"])["tracks"], 5)

    def test_direct_answer_and_early_return(self):
        self.chat.return_value = answer("A genre tag describes musical style.")
        self.assertEqual(self.agent("What is a genre tag?")["model_calls"], 1)
        self.assertEqual(self.agent("Find a song with a solo piano intro")["model_calls"], 0)
        self.chat.assert_called_once()
        self.sql.assert_not_called()

    def test_gold_and_silver_send_identical_tool_results(self):
        self.chat.side_effect = [SEARCH, PROFILE, answer("One track.")] * 2
        exec(self.example, self.env)
        silver = self.env["result"]
        self.assertIn("silver_tracks", self.sql.call_args.args[0])
        self.sql.return_value.collect.return_value = [SimpleNamespace(
            track_count=5, piano_tracks=1, top_genres=[{"genre": "rock", "tag_count": 5}])]
        exec(self.example.replace('PROFILE_SOURCE = "silver"', 'PROFILE_SOURCE = "gold"'), self.env)
        self.assertEqual(silver, self.env["result"])
        self.assertEqual(self.sql.call_count, 2)
        self.assertIn("gold_artist_profiles", self.sql.call_args.args[0])
        self.assertEqual(self.sql.call_args.kwargs["args"], {"artist_id": "artist_466654"})
        calls = self.chat.call_args_list
        self.assertEqual([c.kwargs["body"] for c in calls[:3]], [c.kwargs["body"] for c in calls[3:]])

    def test_gold_handles_no_genres_and_no_tracks(self):
        self.sql.return_value.collect.return_value = [SimpleNamespace(
            track_count=1, piano_tracks=0, top_genres=None)]
        fetch = self.env["get_artist_profile"]
        self.assertEqual(fetch("artist_000989", "gold")["top_genres"], {})
        self.sql.return_value.collect.return_value = []
        self.assertEqual(fetch("artist_999999", "gold"),
                         {"artist_id": "artist_999999", "tracks": 0, "piano_tracks": 0, "top_genres": {}})

    def test_profile_source_is_controlled_by_python(self):
        with self.assertRaisesRegex(ValueError, "silver or gold"):
            self.agent("Profile artist_466654", profile_source="other")
        self.chat.assert_not_called()
        self.chat.return_value = action("get_artist_profile",
                                        {"artist_id": "artist_466654", "profile_source": "gold"}, "p")
        with self.assertRaisesRegex(ValueError, "invalid arguments"):
            self.agent("Profile artist_466654")
        self.sql.assert_not_called()
        self.search.assert_not_called()

    def test_explicit_id_and_no_cross_question_state(self):
        self.chat.side_effect = [PROFILE, answer("Five tracks."), PROFILE]
        self.assertEqual(self.agent("Profile artist_466654")["model_calls"], 2)
        with self.assertRaisesRegex(ValueError, "unverified"):
            self.agent("Show another artist")
        self.sql.assert_called_once()

    def test_stop_on_bad_or_repeated_actions(self):
        for reply in [answer("cut off", "length"), action("other", {}, "x"),
                      action("search_tracks", {"query": ""}, "e"), PROFILE]:
            self.chat.return_value = reply
            with self.assertRaises(ValueError):
                self.agent("Find rock")
        self.search.assert_not_called()
        self.sql.assert_not_called()
        self.chat.side_effect = [SEARCH, action("search_tracks", {"query": "jazz"}, "next")]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            self.agent("Find rock")
        self.search.assert_called_once()

    def test_last_turn_cannot_run_a_tool(self):
        self.chat.side_effect = [SEARCH, PROFILE, SEARCH]
        with self.assertRaisesRegex(ValueError, "Unexpected tool"):
            self.agent("Find piano music and profile its artist")
        self.assertEqual(self.chat.call_count, 3)
        self.search.assert_called_once()
        self.sql.assert_called_once()

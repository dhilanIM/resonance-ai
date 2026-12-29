"""Run the source notebook with simulated workspace services."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def answer(payload, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": json.dumps(payload)}}]}


class MusicAssistantTest(unittest.TestCase):
    def setUp(self):
        client = Mock()
        self.search = client.vector_search_indexes.query_index
        self.chat = client.api_client.do
        self.spark = Mock()
        self.spark.sql.return_value.first.return_value = ["offline"]
        self.spark.sql.return_value.collect.return_value = [
            SimpleNamespace(mood=m) for m in ["melancholic", "romantic", "sad"]
        ]
        self.env = {"spark": self.spark, "print": Mock()}
        modules = {"mlflow": Mock(trace=lambda fn: fn),
                   "databricks.sdk": Mock(WorkspaceClient=Mock(return_value=client))}
        self.hits = [["artist_a", "track_a", "Genres: alternativerock. Instruments: piano. "
                      "Moods and themes: melancholic", 0.8],
                     ["artist_b", "track_b", "Genres: rock. Instruments: electricguitar", 0.7]]
        self.search.return_value = SimpleNamespace(
            manifest=SimpleNamespace(columns=[SimpleNamespace(name=name) for name in
                                              ["artist_id", "track_id", "search_text", "score"]]),
            result=SimpleNamespace(data_array=self.hits),
        )
        self.pick = dict(track_id="track_a", tags=["piano", "melancholic", "alternativerock"],
                         explanation="Melancholic piano fits your alternative rock request.")
        self.chat.return_value = answer(self.pick)
        path = Path(__file__).resolve().parents[1] / "notebooks/09_music_assistant.py"
        code, self.example = path.read_text(encoding="utf-8").rsplit("# COMMAND ----------", 1)
        with patch.dict("sys.modules", modules):
            exec(compile(code, str(path), "exec"), self.env)
        self.recommend = self.env["recommend_music"]

    def test_example(self):
        exec(self.example, self.env)
        self.chat.assert_called_once()
        self.search.assert_called_once()
        self.assertEqual(self.search.call_args.kwargs["query_type"], "HYBRID")
        self.assertEqual(self.env["pick"]["artist_id"], "artist_a")
        self.assertEqual(self.env["pick"]["evidence"], self.hits[0][2])

    def test_expansion_only_affects_retrieval(self):
        request = "Nostalgic piano"
        self.chat.side_effect = [answer({"tags": ["melancholic", "romantic", "sad"]}), answer(self.pick)]
        self.recommend(request, expand=True)
        self.assertEqual(self.search.call_args.kwargs["query_text"], request + " melancholic romantic")
        payload = json.loads(self.chat.call_args.kwargs["body"]["messages"][1]["content"])
        self.assertEqual(payload["request"], request)
        self.assertNotIn("score", payload["tracks"][0])

    def test_invalid_expansion_or_empty_request(self):
        self.chat.return_value = answer({"tags": ["unknown"]})
        with self.assertRaises(ValueError):
            self.recommend("piano", expand=True)
        with self.assertRaises(ValueError):
            self.recommend("  ")
        self.search.assert_not_called()

    def test_no_results(self):
        self.hits.clear()
        self.assertIsNone(self.recommend("jazz")["pick"])
        self.chat.assert_not_called()

    def test_opening_check_skips_search_and_generation(self):
        for request in [
            "Find me an alternative rock song that starts with a solo piano intro.",
            "Find me an alternative rock song where the piano is the first instrument you hear.",
            "The first instrument I hear should be guitar.",
            "A track that opens with guitar",
            "I want a piano INTRO.",
        ]:
            with self.subTest(request=request):
                result = self.recommend(request, expand=True)
                self.assertIsNone(result["pick"])
                self.assertIsNone(result["query"])
                self.assertIn("can't verify", result["reason"])
        self.search.assert_not_called()
        self.chat.assert_not_called()

    def test_ordinary_piano_request_still_searches(self):
        result = self.recommend("Find me a melancholic alternative rock track with piano.")
        self.assertIsNotNone(result["pick"])
        self.search.assert_called_once()

    def test_decline(self):
        self.chat.return_value = answer(dict(track_id="", tags=[], explanation=""))
        result = self.recommend("Relaxing jazz")
        self.assertIsNone(result["pick"])
        self.assertIsNone(result["reason"])
        self.chat.assert_called_once()

    def test_unverified_answer(self):
        for response in [answer(dict(self.pick, track_id="invented")),
                         answer(dict(self.pick, tags=["rock"])),
                         answer(dict(self.pick, tags=[])), answer(self.pick, reason="length")]:
            self.chat.return_value = response
            with self.assertRaises(ValueError):
                self.recommend("piano")

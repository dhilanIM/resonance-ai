"""Offline checks for lesson 03 using the local catalog and a simulated response."""

import ast
import csv
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import Mock

from pydantic import BaseModel, ConfigDict, ValidationError
from resonance_app.catalog import MODEL, TRACKS, handle


ROOT = Path(__file__).resolve().parents[1]


class MusicSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / "notebooks/03_music_search.py").read_text(encoding="utf-8")
        env = dict(globals(), print=Mock())
        for node in ast.parse(source).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) or (
                isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]), "lesson03", "exec"), env)
        cls.lab = env
        cls.db = sqlite3.connect(":memory:")
        cls.addClassCleanup(cls.db.close)
        cls.db.create_function("array_contains", 2, lambda a, v: v in json.loads(a))
        cls.db.execute("CREATE TABLE silver(track_id, artist_id, duration_s, genres, instruments, moods)")
        cls.sql = env["SEARCH_SQL"].replace("workspace.resonance.silver_tracks", "silver")
        prefixes = {"genre": "genre---", "instrument": "instrument---", "mood": "mood/theme---"}
        vocab = {key: set() for key in prefixes}
        with (ROOT / "data/mtg_jamendo.tsv").open(encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)
            for track, artist, _, _, duration, *tags in reader:
                arrays = []
                for key, prefix in prefixes.items():
                    labels = sorted(t[len(prefix):] for t in tags if t.startswith(prefix))
                    vocab[key].update(labels)
                    arrays.append(json.dumps(labels))
                cls.db.execute("INSERT INTO silver VALUES (?,?,?,?,?,?)", (track, artist, float(duration), *arrays))
        cls.vocab = {k: sorted(v) for k, v in vocab.items()}

    def test_full_catalog(self):
        for genre, instrument, mood, expected in [
            ("any", "piano", "melancholic", (165, 65)),
            ("jazz", "any", "relaxing", (62, 21)),
            ("alternativerock", "piano", "any", (41, 29)),
            ("alternativerock", "piano", "melancholic", (3, 3)),
        ]:
            text = json.dumps(dict(genre=genre, instrument=instrument, mood=mood))
            filters = self.lab["validate_filters"](text, self.vocab)
            rows = self.db.execute(self.sql, filters.model_dump()).fetchall()
            self.assertEqual(rows[0][-2:], expected)
            self.assertEqual(len({row[1] for row in rows}), 3)

    def test_deployed_sad_then_piano_shortlist(self):
        """Replay the observed filters with the app's SQL against the complete TSV."""
        first = {"genre": "any", "instrument": "any", "mood": "sad"}
        refined = dict(first, instrument="piano")
        decisions = iter([first, refined])
        prompts = []

        def query(stage, statement, **params):
            if statement == MODEL:
                prompts.append(json.loads(params["prompt"].split("\nListener data: ", 1)[1]))
                return [json.dumps(dict(next(decisions), action="search"))]
            self.assertEqual(statement, TRACKS)
            # SQLite stores arrays as JSON text. Keep the app's filters, ordering and limit.
            sql = statement.replace("workspace.resonance.silver_tracks", "silver")
            sql = sql.replace("to_json(named_struct(", "json_object(").replace("moods))", "moods)")
            items = []
            for (raw,) in self.db.execute(sql, params):
                item = json.loads(raw)
                for key in ("genres", "instruments", "moods"):
                    item[key] = json.loads(item[key])
                items.append(json.dumps(item))
            return items

        db = Mock()
        db.query.side_effect = query
        initial = handle({"text": "I love sad songs. Recommend some."}, self.vocab, db)
        self.assertEqual(initial["tracks"][0]["track"], "track_0022546")
        result = handle({"text": "Add piano to my preferences.", "filters": initial["filters"]},
                        self.vocab, db)
        self.assertEqual(prompts[1]["preferences"], first)
        self.assertEqual(result["filters"], refined)
        for filters, counts in [(first, (749, 223)), (refined, (310, 109))]:
            self.assertEqual(self.db.execute(self.sql, filters).fetchone()[-2:], counts)
        tracks = result["tracks"]
        self.assertEqual(len(tracks), 10)
        self.assertEqual([r["track"] for r in tracks[:8]], [
            "track_0025225", "track_0025240", "track_0026439", "track_0044674",
            "track_0109962", "track_0111582", "track_0259324", "track_0259327"])
        self.assertEqual(tracks[6]["artist"], "artist_003786")
        self.assertEqual(tracks[6]["genres"], ["classical", "easylistening", "newage"])
        for track in tracks:
            self.assertIn("sad", track["moods"])
            self.assertIn("piano", track["instruments"])

    def test_invalid_filters(self):
        for text in [
            "incomplete", '{"mood":"sad"}',
            '{"genre":"any","instrument":"any","mood":"any"}',
            '{"genre":"rock","instrument":"electricguitar","mood":"aggressive"}',
            '{"genre":"rock","instrument":"electricguitar","mood":"unsupported"}',
            '{"genre":"rock","instrument":"any","mood":"any","sql":"SELECT 1"}',
        ]:
            with self.assertRaises(ValueError):
                self.lab["validate_filters"](text, self.vocab)

    def test_response_handling(self):
        client = Mock()
        message = {"content": '{"genre":"any","instrument":"piano","mood":"melancholic"}'}
        choice = {"finish_reason": "stop", "message": message}
        client.api_client.do.return_value = {"choices": [choice]}
        call = self.lab["interpret"]
        self.assertEqual(call(client, "melancholic piano", self.vocab).instrument, "piano")
        body = client.api_client.do.call_args.kwargs["body"]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(body["model"], "system.ai.meta-llama-3-3-70b-instruct")
        choice["finish_reason"] = "length"
        self.assertIsNone(call(client, "test", self.vocab, use_schema=False))
        self.assertNotIn("response_format", client.api_client.do.call_args.kwargs["body"])
        choice["finish_reason"] = "stop"
        message["content"] = "invalid"
        self.assertIsNone(call(client, "test", self.vocab))

"""Run notebook 21 with simulated clicks, chat completions and a real SQL sample."""

import csv
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "notebooks/21_resonance_chat.py"


class Widget:
    def __init__(self, children=(), **options):
        self.children = children
        vars(self).update(options)

    def on_click(self, handler):
        self.click = lambda: handler(self)


class ChatTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("array_contains", 2, lambda labels, tag: tag in labels.split("|"))
        self.db.execute("CREATE TABLE silver_tracks(track_id, artist_id, genres, instruments, moods)")
        with (ROOT / "data/piano_rock.csv").open(encoding="utf-8") as source:
            self.db.executemany("INSERT INTO silver_tracks VALUES (:track_id,:artist_id,:genres,:instruments,:moods)",
                                csv.DictReader(source))
        self.profiles = []
        self.api = Mock()
        self.chat = self.api.api_client.do
        self.env = {"spark": self}
        self.sql_model = Mock()
        show = Mock()
        widgets = SimpleNamespace(**{key: Widget for key in "HTML Layout Text Button Label VBox HBox".split()})
        with patch.dict("sys.modules", {"mlflow": Mock(trace=lambda fn: fn),
                                       "databricks.sdk": SimpleNamespace(WorkspaceClient=lambda: self.api),
                                       "ipywidgets": widgets, "IPython.display": SimpleNamespace(display=show)}):
            exec(compile(BOOK.read_text(encoding="utf-8"), str(BOOK), "exec"), self.env)
        self.card, self.entry, controls, self.status = show.call_args.args[0].children
        self.send, self.more, self.profile, self.reset = controls.children
        self.reply()

    def sql(self, statement, args=None):
        if "current_user()" in statement:
            return SimpleNamespace(first=lambda: ["offline"])
        if "ai_query(" in statement:
            self.assertIn("'system.ai.meta-llama-3-3-70b-instruct', :prompt", statement)
            self.assertEqual(set(args), {"prompt"})
            content = self.sql_model(args["prompt"])
            return SimpleNamespace(first=lambda: SimpleNamespace(model_reply=content))
        if "explode(" in statement:
            rows = [SimpleNamespace(tag_type=key, tag=tag) for key, tag in (
                ("genre", "alternativerock"), ("instrument", "piano"), ("mood", "melancholic"),
                ("instrument", "theremin"), ("mood", "sad"))]
        elif "gold_artist_profiles" in statement:
            self.profiles.append(args["artist_id"])
            rows = [SimpleNamespace(track_count=29, piano_tracks=3, top_genres=[{"genre": "rock"}])]
        else:
            rows = []
            for row in self.db.execute(statement.replace("workspace.resonance.", ""), args):
                item = dict(row)
                for key in ("genres", "instruments", "moods"):
                    item[key] = item[key].split("|") if item[key] else []
                rows.append(SimpleNamespace(asDict=lambda value=item: value))
        return SimpleNamespace(collect=lambda: rows)

    def reply(self, action="search", genre="alternativerock", instrument="piano", mood="any"):
        data = dict(action=action, genre=genre, instrument=instrument, mood=mood)
        self.sql_model.return_value = json.dumps(data)
        self.chat.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]}

    def test_controls_and_reset(self):
        self.chat.assert_not_called()
        self.sql_model.assert_not_called()
        self.send.click()
        self.assertIn("track_1279792", self.card.value)
        self.profile.click()
        self.assertIn("29 catalog tracks", self.card.value)
        self.more.click()
        self.profile.click()
        self.assertEqual(self.profiles[0], "artist_350347")
        self.assertNotEqual(self.profiles[1], self.profiles[0])
        self.assertIn(self.profiles[1], self.card.value)
        self.reset.click()
        self.profile.click()
        self.assertIn("Find a track first", self.card.value)
        self.assertEqual(self.env["session"].filters, {})
        self.sql_model.assert_called_once()
        self.chat.assert_not_called()

    def test_refine_and_profile_by_text(self):
        ask = self.env["ask"]
        ask("Find alternative rock with piano")
        self.reply(mood="melancholic")
        self.assertIn("track_1387752", ask("Make it melancholic"))
        body = self.chat.call_args.kwargs["body"]
        self.assertEqual(json.loads(body["messages"][1]["content"])["preferences"],
                         {"genre": "alternativerock", "instrument": "piano", "mood": "any"})
        self.reply(action="profile")
        self.assertIn("artist_347867", ask("Which genres does this artist play?"))

    def test_no_matches_clears_selection(self):
        self.send.click()
        self.reply(instrument="theremin")
        self.entry.value = "Replace piano with theremin"
        self.send.click()
        self.assertIn("No tracks match", self.card.value)
        self.profile.click()
        self.assertEqual(self.profiles, [])

    def test_guard_and_html_escaping(self):
        self.entry.value = "<script>Find a song with a piano intro</script>"
        self.send.click()
        self.assertNotIn("<script>", self.card.value)
        self.assertIn("cannot verify", self.card.value)
        self.chat.assert_not_called()
        self.sql_model.assert_not_called()

    def test_invalid_tag_cannot_start_search(self):
        self.reply(genre="madeup")
        self.send.click()
        self.assertIsNone(self.env["session"].selected)
        self.assertIn("Try one genre", self.card.value)

    def test_failed_send_shows_stage_and_keeps_request(self):
        self.entry.value = "i love sad songs. recommend some"
        self.sql_model.side_effect = RuntimeError("Service <busy> Bearer abcdef")
        self.send.click()
        self.assertIn("Interpret request (ai_query) · RuntimeError", self.status.value)
        self.assertIn("Service &lt;busy&gt;", self.status.value)
        self.assertNotIn("abcdef", self.status.value)
        self.assertEqual(self.entry.value, "i love sad songs. recommend some")
        self.assertFalse(self.send.disabled)
        self.sql_model.assert_called_once()
        self.chat.assert_not_called()

    def test_silver_and_gold_errors_are_distinct(self):
        with patch.dict(self.env, {"search_tracks": Mock(side_effect=RuntimeError("SQL unavailable"))}):
            self.send.click()
            self.assertIn("Search Silver · RuntimeError · SQL unavailable", self.status.value)
        self.send.click()
        with patch.dict(self.env, {"artist_profile": Mock(side_effect=RuntimeError("No profile access"))}):
            self.profile.click()
            self.assertIn("Read Gold profile · RuntimeError · No profile access", self.status.value)

    def test_trace_id_error_does_not_discard_answer(self):
        self.env["mlflow"].get_last_active_trace_id.side_effect = RuntimeError("No trace")
        self.send.click()
        self.assertIn("track_1279792", self.card.value)
        self.assertIn("Answer ready, trace ID unavailable", self.status.value)
        self.sql_model.assert_called_once()
        self.chat.assert_not_called()

    def test_cell_controls_reuse_current_selection_and_do_not_repeat_inference(self):
        self.env["displayHTML"] = display = Mock()
        self.env["ask"]("Find piano rock")
        show = self.env["show_result"]
        show()
        self.assertIn("track_1279792", display.call_args.args[0])
        show(shortcut="profile")
        self.assertIn("29 catalog tracks", display.call_args.args[0])
        show(shortcut="next")
        self.assertNotIn("track_1279792", display.call_args.args[0])
        self.chat.assert_called_once()

    def test_widget_works_without_sdk_command_token_and_ignores_redefined_ask(self):
        self.chat.side_effect = RuntimeError("Missing api_token from command execution")
        self.env["ask"] = Mock(side_effect=RecursionError("diagnostic wrapper"))
        self.reply(genre="any", instrument="any", mood="sad")
        self.send.click()
        self.assertIn("track_0044674", self.card.value)
        self.assertIn("sad", self.card.value)
        self.assertIn("I love sad songs. Recommend some.", self.sql_model.call_args.args[0])
        self.env["ask"].assert_not_called()
        self.chat.assert_not_called()

    def test_widget_binds_user_input_and_keeps_filters(self):
        self.send.click()
        self.entry.value = "I'm looking for sad songs. ' --"
        self.reply(mood="sad")
        self.send.click()
        payload = json.loads(self.sql_model.call_args.args[0].splitlines()[-1])
        self.assertEqual(payload["request"], "I'm looking for sad songs. ' --")
        self.assertEqual(payload["preferences"], {"genre": "alternativerock", "instrument": "piano", "mood": "any"})
        self.assertNotIn(payload["request"], self.env["MODEL_SQL"])
        self.chat.assert_not_called()

    def test_invalid_sql_model_results_do_not_launch_a_second_request(self):
        for response in (None, "", "broken json"):
            self.sql_model.return_value = response
            self.send.click()
            self.assertIn("Retry cell", self.status.value)
            self.assertIsNone(self.env["session"].selected)
        self.assertEqual(self.sql_model.call_count, 3)
        self.chat.assert_not_called()

    def test_cell_retry_only_runs_once_and_updates_the_same_card(self):
        self.reply(genre="any", instrument="any", mood="sad")
        self.sql_model.side_effect = RuntimeError("SQL unavailable")
        self.send.click()
        self.assertIn("Retry cell", self.status.value)
        self.sql_model.assert_called_once()
        self.chat.assert_not_called()
        self.env["retry_pending"]()
        self.assertIn("track_0044674", self.card.value)
        self.assertIn("sad", self.card.value)
        self.assertEqual(self.entry.value, "")
        self.env["retry_pending"]()
        self.chat.assert_called_once()
        self.sql_model.assert_called_once()
        self.assertTrue(self.sql_model.call_args.args[0].endswith(self.chat.call_args.kwargs["body"]["messages"][1]["content"]))

    def test_reset_cancels_pending_request(self):
        self.sql_model.side_effect = RuntimeError("No context")
        self.send.click()
        self.reset.click()
        self.env["retry_pending"]()
        self.assertIn("Session cleared", self.status.value)
        self.chat.assert_not_called()
        self.sql_model.assert_called_once()

    def test_retry_never_loops_on_repeated_failures(self):
        self.sql_model.side_effect = RuntimeError("Missing context")
        self.chat.side_effect = RuntimeError("Missing context")
        self.send.click()
        self.env["retry_pending"]()
        self.env["retry_pending"]()
        self.assertNotIn("Retry cell", self.status.value)
        self.assertIn("Missing context", self.status.value)
        self.chat.assert_called_once()
        self.sql_model.assert_called_once()

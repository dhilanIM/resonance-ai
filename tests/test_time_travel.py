"""Exercise notebook control flow against a simulated version history, without Spark."""

import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "19_time_travel.py"


class TimeTravelTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.version = 6  # The notebook must discover the actual initial version.
        self.initial = [("T01", "calm"), ("T02", "melancholic"), ("T03", "energetic")]
        self.snapshots = {7: self.initial, 8: self.initial[::2], 9: self.initial}
        self.preview = self.initial
        self.saved = self.initial
        self.live = self.initial[::2]
        self.preview_read = False
        self.operations = {6: "CREATE TABLE", 7: "WRITE"}
        self.during_preview = []
        self.after_delete = []
        self.after_restore = []
        self.restored = False
        self.env = {"spark": self, "display": Mock(), "print": Mock()}

    def commit(self, *operations):
        for operation in operations:
            self.version += 1
            self.operations[self.version] = operation

    def sql(self, statement):
        query = " ".join(statement.split())
        self.calls.append(query)
        if query.startswith("CREATE TABLE "):
            self.table = query.split()[2]
            self.assertRegex(self.table, r"^workspace\.resonance\.lab19_[a-f0-9]{32}$")
        query = query.replace(self.table, "lab")
        rows = []
        if query == "CREATE TABLE lab (track_id STRING, mood STRING) USING DELTA":
            self.assertEqual(self.version, 6)
        elif query.startswith("INSERT INTO lab VALUES"):
            self.assertEqual(re.findall(r"\('([^']+)', '([^']+)'\)", query), self.initial)
            self.version = 7
        elif query == "DESCRIBE HISTORY lab":
            rows = [{"version": v, "operation": op} for v, op in reversed(self.operations.items())]
        elif query == "SELECT track_id, mood FROM lab ORDER BY track_id":
            if self.restored:
                rows = self.snapshots[9]
            else:
                rows = self.live if self.preview_read else self.snapshots[7]
        elif query == "DELETE FROM lab WHERE track_id = 'T02'":
            self.commit("DELETE", *self.after_delete)
        elif query == "SELECT track_id, mood FROM lab VERSION AS OF 7 ORDER BY track_id":
            if self.version == 7:
                rows = self.saved
            else:
                self.preview_read = True
                rows = self.preview
                self.commit(*self.during_preview)
        elif match := re.fullmatch("SELECT track_id, mood FROM lab VERSION AS OF ([0-9]+) ORDER BY track_id", query):
            operation = self.operations[int(match[1])]
            rows = self.snapshots[{"DELETE": 8, "RESTORE": 9}[operation]]
        elif query == "RESTORE TABLE lab TO VERSION AS OF 7":
            self.commit("RESTORE", *self.after_restore)
            self.restored = True
        elif query != "DROP TABLE lab":
            self.fail(query)
        return SimpleNamespace(collect=lambda: rows)

    def run_lesson(self):
        with patch.dict("sys.modules", {"pandas": SimpleNamespace(DataFrame=list)}):
            exec(compile(NOTEBOOK.read_text(encoding="utf-8"), str(NOTEBOOK), "exec"), self.env)

    def test_preview_and_restore(self):
        self.run_lesson()
        report = self.env["report"]
        self.assertEqual([(r["version_read"], r["current_version"]) for r in report],
                         [(7, 7), (8, 8), (7, 8), (9, 9)])
        self.assertEqual([r["tracks_read"] for r in report],
                         ["T01, T02, T03", "T01, T03", "T01, T02, T03", "T01, T02, T03"])
        self.assertEqual(self.calls[-1], f"DROP TABLE {self.table}")

    def test_bad_preview_prevents_restore_and_cleans_up(self):
        self.preview = self.initial[:2]
        with self.assertRaisesRegex(ValueError, "Time travel at v7.*expected.*T03.*got.*Restore skipped"):
            self.run_lesson()
        self.assertEqual(self.version, 8)
        self.assertEqual(self.calls[-1], f"DROP TABLE {self.table}")

    def test_changed_mood_fails_verification(self):
        self.snapshots[9] = [("T01", "sad"), *self.initial[1:]]
        with self.assertRaisesRegex(ValueError, "After restore at v9.*got.*sad"):
            self.run_lesson()
        self.assertEqual(self.calls[-1], f"DROP TABLE {self.table}")

    def assert_stops(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self.run_lesson()
        self.assertFalse(any(q.startswith("RESTORE TABLE") for q in self.calls))
        self.assertEqual(self.calls[-1], f"DROP TABLE {self.table}")
        self.assertIn("History (version, operation)", str(self.env["print"].call_args_list))

    def test_bad_initial_rows(self):
        self.snapshots[7] = []
        self.assert_stops("Initial at v7.*Delete skipped")

    def test_historical_read_precedes_delete(self):
        self.saved = []
        self.assert_stops("Saved version at v7.*Delete skipped")
        self.assertFalse(any(q.startswith("DELETE FROM") for q in self.calls))

    def test_unexpected_delete_result(self):
        self.snapshots[8] = self.initial
        self.assert_stops("After delete at v8.*Restore skipped")

    def test_preview_must_leave_current_rows_intact(self):
        self.live = self.initial
        self.assert_stops("Current after preview at v8.*Restore skipped")

    def test_intervening_commit_prevents_restore(self):
        self.during_preview = ["WRITE"]
        self.assert_stops("Found .*WRITE.*Restore skipped")

    def test_optimize_during_preview_preserves_rows_and_allows_restore(self):
        self.during_preview = ["OPTIMIZE"]
        self.run_lesson()
        report = self.env["report"]
        self.assertEqual([(r["version_read"], r["current_version"]) for r in report],
                         [(7, 7), (8, 8), (7, 9), (10, 10)])
        self.assertEqual(report[-1]["tracks_read"], "T01, T02, T03")
        self.assertTrue(self.restored)

    def test_optimize_cannot_hide_a_changed_mood(self):
        self.during_preview = ["OPTIMIZE"]
        self.live = [("T01", "sad"), ("T03", "energetic")]
        self.assert_stops("Current after preview at v9.*Restore skipped")

    def test_optimize_cannot_hide_another_write(self):
        self.during_preview = ["OPTIMIZE", "WRITE", "OPTIMIZE"]
        self.assert_stops("Found .*WRITE.*Restore skipped")

    def test_optimize_immediately_after_delete_and_restore(self):
        self.after_delete = ["OPTIMIZE"]
        self.during_preview = ["OPTIMIZE", "OPTIMIZE"]
        self.after_restore = ["OPTIMIZE"]
        self.run_lesson()
        report = self.env["report"]
        self.assertEqual([r["operation"] for r in report],
                         ["WRITE", "DELETE", "SELECT (read only)", "RESTORE"])
        self.assertEqual([r["current_version"] for r in report], [7, 9, 11, 13])

    def test_missing_commit_blocks_restore(self):
        self.run_lesson()
        with self.assertRaisesRegex(ValueError, "Restore skipped"):
            self.env["checked_commit"]([(10, "OPTIMIZE"), (8, "DELETE"), (7, "WRITE")], 7, "DELETE")

    def test_failed_creation_never_drops_existing_table(self):
        self.env["spark"] = SimpleNamespace(sql=Mock(side_effect=RuntimeError("already exists")))
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            self.run_lesson()
        self.env["spark"].sql.assert_called_once()

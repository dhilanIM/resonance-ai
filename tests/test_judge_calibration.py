"""Run the paired calibration notebook with simulated inference and tracking."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


def completion(**changes):
    grade = dict(groundedness="Pass", groundedness_reason="Tags support it.",
                 relevance="Partial", relevance_reason="One element is missing.")
    grade.update(changes)
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(grade)}}],
            "usage": {"total_tokens": 100}}


class JudgeCalibrationTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/12_judge_calibration.py"
        cells = path.read_text(encoding="utf8").split("# COMMAND ----------")
        self.setup, self.prompts, self.collect, self.log, self.report = cells[2::2]
        self.tracker = MagicMock()
        self.api = Mock()
        self.call = self.api.api_client.do
        self.call.return_value = completion()
        self.env = dict(spark=MagicMock(), print=Mock(), display=Mock())
        modules = {"mlflow": self.tracker, "pandas": Mock(),
                   "databricks.sdk": SimpleNamespace(WorkspaceClient=lambda: self.api)}
        with patch.dict("sys.modules", modules):
            exec(self.setup, self.env)
            exec(self.prompts, self.env)

    def test_paired_inputs_and_no_holdout_labels(self):
        exec(self.collect, self.env)
        self.assertEqual(self.call.call_count, 8)
        bodies = [call.kwargs["body"] for call in self.call.call_args_list]
        self.assertEqual([len(b["messages"]) for b in bodies], [2, 6, 6, 2, 2, 6, 6, 2])
        for i, item in enumerate(self.env["HOLDOUT"].values()):
            left, right = bodies[2*i : 2*i+2]
            self.assertEqual(left["messages"][0], right["messages"][0])
            self.assertEqual(left["messages"][-1], right["messages"][-1])
            self.assertEqual(json.loads(left["messages"][-1]["content"]), item)
            self.assertEqual(set(item), {"answer", "evidence", "question"})
            for body in (left, right):
                for msg in body["messages"][1:-1]:
                    self.assertNotIn(item["question"], msg["content"])
        exec(self.log, self.env)
        exec(self.report, self.env)
        exec(self.report, self.env)
        self.assertEqual(self.call.call_count, 8)
        self.assertEqual(self.tracker.log_metrics.call_count, 2)
        for call in self.tracker.log_metrics.call_args_list:
            self.assertEqual(call.args[0]["total_tokens"], 400)
            self.assertEqual(call.args[0]["label_agreement"], 3/8)
        params = [call.args[0] for call in self.tracker.log_params.call_args_list]
        self.assertEqual([p["examples"] for p in params], [0, 2])
        self.assertEqual(params[0]["comparison_id"], params[1]["comparison_id"])

    def test_resume_only_missing_calls(self):
        self.call.side_effect = [completion(), completion(), {"choices": []}]
        with self.assertRaisesRegex(ValueError, "Incomplete response"):
            exec(self.collect, self.env)
        self.assertEqual(len(self.env["cache"]), 2)
        self.call.side_effect = None
        exec(self.collect, self.env)
        self.assertEqual(self.call.call_count, 9)
        exec(self.collect, self.env)
        self.assertEqual(self.call.call_count, 9)
        self.assertEqual(len(self.env["results"]), 8)

    def test_invalid_labels_and_missing_reasons_are_not_cached(self):
        for bad in [completion(relevance="Maybe"), completion(groundedness_reason="   ")]:
            self.call.return_value = bad
            with self.assertRaises(ValueError):
                exec(self.collect, self.env)
            self.assertEqual(self.env["cache"], {})

    def test_incomplete_or_duplicate_collection_is_not_logged(self):
        exec(self.collect, self.env)
        rows = self.env["results"]
        for broken in (rows[:-1], rows[:-1] + [rows[0]]):
            self.env["results"] = broken
            with self.assertRaisesRegex(ValueError, "Incomplete or duplicate"):
                exec(self.log, self.env)
        self.tracker.start_run.assert_not_called()

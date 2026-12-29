"""Exercise the judge contract and report without calling a model or MLflow."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
import unittest
from unittest.mock import Mock

from pydantic import BaseModel, ConfigDict


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.env = dict(globals(), WorkspaceClient=lambda: self.client, scorer=lambda fn: fn,
                        AssessmentSource=SimpleNamespace, Feedback=SimpleNamespace)
        path = Path(__file__).resolve().parents[1] / "notebooks/11_llm_judge.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) or (
                isinstance(node, ast.Assign) and isinstance(node.value, (ast.Constant, ast.List))
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), self.env)
        self.cases = self.env["cases"]
        self.judgment = dict(groundedness="Pass", groundedness_reason="Piano is tagged.",
                             relevance="Partial", relevance_reason="The intro is omitted.")

    def score(self, case, reason="stop", **updates):
        content = json.dumps({**self.judgment, **updates})
        self.client.api_client.do.return_value = {
            "choices": [{"finish_reason": reason, "message": {"content": content}}]
        }
        return self.env["music_judge"](**case)

    def test_blind_scoring_and_disagreement(self):
        feedback = self.score(self.cases[0], relevance="Pass")
        self.client.api_client.do.assert_called_once()
        body = self.client.api_client.do.call_args.kwargs["body"]
        payload = json.loads(body["messages"][1]["content"])
        self.assertEqual(payload, {**self.cases[0]["inputs"], "answer": self.cases[0]["outputs"]["answer"]})
        self.assertEqual([f.value for f in feedback], ["Pass", "Pass", 0.5])

    def test_invalid_judgment(self):
        for changes in [dict(reason="length"), dict(groundedness="Partial"),
                        dict(relevance="Maybe"), dict(groundedness_reason="   "), dict(extra=True)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.score(self.cases[0], **changes)

    def test_results_are_matched_by_case_and_missing_grades_are_unscored(self):
        frame = Mock()
        rows = []
        for case in reversed(self.cases):
            row = {"response": case["outputs"]}
            for feedback in self.score(case)[:2]:
                row[feedback.name + "/value"] = feedback.value
                row[feedback.name + "/rationale"] = feedback.rationale
            rows.append(row)
        rows[0]["response"] = json.dumps(rows[0]["response"])
        frame.to_dict.return_value = rows
        compare = self.env["compare_judgments"]
        report = compare(frame, self.cases)
        self.assertEqual([(r["case"], r["metric"]) for r in report if not r["agree"]],
                         [("B", "relevance")])
        del rows[0]["judge_relevance/value"]
        report = compare(frame, self.cases)
        self.assertIsNone(report[-1]["agree"])
        self.assertEqual(report[-1]["judge"], "Unscored")
        self.assertEqual(self.client.api_client.do.call_count, 2)

    def test_saved_feedback_beats_same_named_reference_without_rationale_columns(self):
        rows = []
        for example in self.cases:
            items = [
                {"assessment_name": "groundedness", "source": {"source_type": "LLM_JUDGE"},
                 "feedback": {"value": "Pass"}},
                {"assessment_name": "relevance", "source": {"source_type": "LLM_JUDGE"},
                 "feedback": {"value": "Fail"},
                 "rationale": "The answer does not address the required intro."},
                {"assessment_name": "relevance",
                 "expectation": {"value": example["expectations"]["relevance"]}},
                {"assessment_name": "relevance", "source": {"source_type": "HUMAN"},
                 "feedback": {"value": "Partial"}},
            ]
            rows.append({"response": example["outputs"], "assessments": items,
                         "relevance/value": example["expectations"]["relevance"]})
        frame = Mock()
        frame.to_dict.return_value = rows
        report = self.env["compare_judgments"](frame, self.cases)
        self.assertEqual(report[0]["rationale"], "Rationale unavailable")
        self.assertEqual(report[1]["judge"], "Fail")
        self.assertFalse(report[1]["agree"])
        self.assertTrue(report[1]["rationale"].startswith("The answer"))
        self.client.api_client.do.assert_not_called()

    def test_error_with_reference_only_is_not_a_judgment(self):
        frame = Mock()
        frame.to_dict.return_value = [
            {"response": example["outputs"], "groundedness/value": "Pass", "relevance/value": "Pass",
             "assessments": [{"assessment_name": "music_judge",
                              "feedback": {"error": {"error_message": "Service unavailable"}}}]}
            for example in self.cases
        ]
        report = self.env["compare_judgments"](frame, self.cases)
        self.assertTrue(all(r["agree"] is None and r["rationale"] == "Service unavailable"
                            for r in report))

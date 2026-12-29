"""Exercise the notebook's pure Python functions without a Databricks session."""

import ast
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from pydantic import BaseModel, ConfigDict


class RewriteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks/07_query_rewriting.py"
        source = path.read_text(encoding="utf-8")
        cls.env = dict(globals(), print=Mock())
        for node in ast.parse(source).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) or (
                isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), cls.env)

    def setUp(self):
        self.api = Mock()
        self.catalog = {str(i): (["piano"], ["melancholic"] if i == 0 else []) for i in range(5)}
        columns = [SimpleNamespace(name=k) for k in ["track_id", "artist_id", "search_text", "score"]]
        self.api.vector_search_indexes.query_index.return_value = SimpleNamespace(
            manifest=SimpleNamespace(columns=columns),
            result=SimpleNamespace(data_array=[[key, key, "piano", 0.5] for key in self.catalog]),
        )

    def rewrite(self, content, reason="stop"):
        self.api.api_client.do.return_value = {
            "choices": [{"message": {"content": content}, "finish_reason": reason}],
        }
        return self.env["expand_query"](self.api, self.env["ORIGINAL"], ["emotional", "sad", "warm"])[0]

    def test_paired_search(self):
        original = self.env["ORIGINAL"]
        expanded = self.rewrite('{"tags":["emotional"]}')
        self.assertEqual(expanded, original + " emotional")
        summary, details = self.env["compare"](self.api, original, expanded, self.catalog)
        self.api.api_client.do.assert_called_once()
        calls = self.api.vector_search_indexes.query_index.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual({(c.kwargs["query_type"], c.kwargs["query_text"]) for c in calls},
                         {(m, t) for m in ("ANN", "HYBRID") for t in (original, expanded)})
        self.assertTrue(all(r["both_tags"] == 1 and r["piano"] == 5 for r in summary))
        self.assertEqual(len(details), 20)

    def test_no_expansion(self):
        expanded = self.rewrite('{"tags":[]}')
        self.env["compare"](self.api, self.env["ORIGINAL"], expanded, self.catalog)
        self.assertEqual(self.api.vector_search_indexes.query_index.call_count, 2)

    def test_overlong_answer_keeps_first_two_valid_tags(self):
        tags = ["melancholic", "romantic", "mellow", "sad"]
        self.api.api_client.do.return_value = {
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"tags":["melancholic","romantic","mellow","sad"]}'}}],
            "usage": {"total_tokens": 123},
        }
        text = self.env["ORIGINAL"]
        expanded, seconds, usage, proposed = self.env["expand_query"](self.api, text, tags)
        self.assertEqual(expanded, text + " melancholic romantic")
        self.assertEqual(proposed, tags)
        self.assertEqual(usage["total_tokens"], 123)
        self.assertGreaterEqual(seconds, 0)
        self.api.api_client.do.assert_called_once()
        self.assertEqual(self.env["apply_tags"](text, proposed, tags), expanded)

    def test_invalid_or_partial_rewrite(self):
        for value in ['{"tags":["missing"]}', '{"tags":["sad","sad"]}',
                      '{"tags":["sad","warm","missing"]}', '{"tags":"sad"}', 'invalid']:
            with self.assertRaises(ValueError):
                self.rewrite(value)
        with self.assertRaises(ValueError):
            self.rewrite('{"tags":[]}', reason="length")
        self.api.vector_search_indexes.query_index.assert_not_called()

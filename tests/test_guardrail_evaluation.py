"""Check the MLflow trace comparison with offline trace fixtures."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def trace(time, request, skipped, guard=True):
    result = {"pick": None, "reason": "Unsupported"} if skipped else {"pick": {"track_id": "track_a"}}
    root = SimpleNamespace(name="recommend_music", inputs={"request": request},
                           outputs=result, parent_id=None)
    spans = [root]
    if guard:
        spans.append(SimpleNamespace(name="check_opening", parent_id="root"))
    if not skipped:
        spans.append(SimpleNamespace(name="retrieve_tracks", parent_id="root"))
    return SimpleNamespace(info=SimpleNamespace(request_time=time, trace_id=str(time)),
                           data=SimpleNamespace(spans=spans))


class GuardrailEvaluationTest(unittest.TestCase):
    def test_replay_and_retest(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/10_guardrail_evaluation.py"
        env = dict(spark=Mock(), display=Mock(), print=Mock())
        env["spark"].sql.return_value.first.return_value = ["offline"]
        with patch.dict("sys.modules", {"mlflow": Mock(search_traces=Mock(return_value=[])),
                                        "pandas": Mock()}):
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), env)
        self.assertTrue(all(row["verdict"] == "Unscored" for row in env["report"]))
        control, intro, first = [case[1] for case in env["CASES"]]
        traces = [trace(1, control, False, guard=False), trace(2, intro, True), trace(3, first, False)]
        evaluate = env["evaluate_openings"]
        self.assertEqual([r["verdict"] for r in evaluate(traces)], ["Unscored", "PASS", "FAIL"])
        traces.extend([trace(4, control, False), trace(5, first, True)])
        self.assertEqual([r["verdict"] for r in evaluate(traces)], ["PASS"] * 3)
        self.assertEqual(evaluate(traces)[2]["trace_id"], "5")

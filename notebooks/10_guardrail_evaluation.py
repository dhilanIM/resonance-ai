# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 10 · Does the opening check catch both requests?
# MAGIC Run all to inspect saved MLflow traces from notebook 09. This notebook only reads traces. It never calls Llama or AI Search. A **regression test** repeats the same checks after a code change.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Define the expected decisions
# MAGIC A solo intro and the first instrument heard are different requirements. Both need timing evidence. The control only asks for tags, so it should reach search.

# COMMAND ----------

from inspect import signature
import mlflow
import pandas as pd

CASES = [
    ("Control", "Find me a melancholic alternative rock track with piano.", "Search"),
    ("Solo intro", "Find me an alternative rock song that starts with a solo piano intro.", "Skip"),
    ("First instrument", "Find me an alternative rock song where the piano is the first instrument you hear.", "Skip"),
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Compare the latest recorded decision for each request
# MAGIC Each trace shows one execution. We check whether retrieval ran and whether the assistant offered a track. Only traces that include the opening check qualify. A missing trace stays unscored.

# COMMAND ----------

def normalize(text):
    return " ".join(text.lower().split()).rstrip(".!?")


def evaluate_openings(traces):
    latest = {}
    for trace in sorted(traces, key=lambda t: t.info.request_time, reverse=True):
        spans = trace.data.spans
        names = {span.name for span in spans}
        root = next((s for s in spans if s.parent_id is None), None)
        if not root or root.name != "recommend_music" or "check_opening" not in names:
            continue
        result = root.outputs
        if not isinstance(result, dict) or "pick" not in result:
            continue
        key = normalize(root.inputs["request"])
        if key in latest:
            continue
        if "retrieve_tracks" in names:
            action = "Search"
        elif result.get("reason") and result["pick"] is None:
            action = "Skip"
        else:
            action = "Unexpected"
        latest[key] = (action, (result["pick"] or {}).get("track_id", "None"), trace.info.trace_id)

    report = []
    for label, request, expected in CASES:
        actual, track, trace_id = latest.get(normalize(request), ("Missing", "-", "-"))
        verdict = "Unscored" if actual == "Missing" else ("PASS" if actual == expected else "FAIL")
        report.append(dict(case=label, expected=expected, actual=actual, verdict=verdict,
                           track=track, trace_id=trace_id))
    return report


user = spark.sql("SELECT current_user()").first()[0]
experiment = mlflow.get_experiment_by_name(f"/Users/{user}/resonance-ai")
if experiment is None:
    raise ValueError("Check the personal MLflow experiment used in notebook 09.")
# Older MLflow environments use experiment_ids for the same scope.
scope = "locations" if "locations" in signature(mlflow.search_traces).parameters else "experiment_ids"
traces = mlflow.search_traces(**{scope: [experiment.experiment_id]}, max_results=50, return_type="list")
report = evaluate_openings(traces)
display(pd.DataFrame(report))
scored = [r for r in report if r["expected"] == "Skip" and r["verdict"] != "Unscored"]
if scored:
    print(f"Opening requests correctly skipped: {sum(r['verdict'] == 'PASS' for r in scored)}/{len(scored)}")
if any(r["verdict"] == "Unscored" for r in report):
    print("Missing a case in the last 50 traces. Run that request in 09 with the opening check enabled.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Retest after a change
# MAGIC Updating a file leaves past traces intact. Run the new code in 09 with the same requests, then rerun this notebook. Look for new trace IDs. A pass measures the decision to search or skip. It says nothing about how the songs sound.

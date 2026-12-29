# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 04 · Evaluate five searches
# MAGIC Import this notebook beside 03_music_search. From the end of 03, run `%run ./04_evaluate_search` in its own cell. That loads the helpers without calling Llama.
# MAGIC
# MAGIC In the next cell, run `cases = collect_cases(spark, music_search, MODEL)`. This calls the traced search once per question. Finally run `evaluation = score_cases(cases)`. Rerunning only the scoring cell reuses the predictions.
# MAGIC
# MAGIC **What we measure** · Each filter gets a point for matching its reference. Exact match requires all three. Timing includes the entire traced search, including Spark when retrieval runs. These checks measure filter extraction, not musical taste.

# COMMAND ----------

import time

import mlflow
import pandas as pd
from mlflow.genai.scorers import scorer


def collect_cases(session, search, model):
    table = "workspace.resonance.evaluation_dataset"
    rows = session.table(table).limit(6).collect()
    fields = ("genre", "instrument", "mood")
    if len(rows) != 5 or len({r.query for r in rows}) != 5:
        raise ValueError(f"Expected exactly five distinct requests in {table}. Check the table first.")
    for row in rows:
        labels = [row.query] + [row[f"expected_{field}"] for field in fields]
        if not all(isinstance(value, str) and value.strip() for value in labels):
            raise ValueError("Every question and expected filter needs a value.")

    cases = []
    for row in sorted(rows, key=lambda r: r.query):
        expected = {field: row[f"expected_{field}"] for field in fields}
        start = time.perf_counter()
        result = search(row.query)
        elapsed = time.perf_counter() - start
        cases.append({
            "inputs": {"text": row.query},
            "expectations": expected,
            "outputs": {**result, "latency_s": elapsed, "model": model},
        })
    return cases


# COMMAND ----------

# MAGIC %md
# MAGIC ## Score the saved answers
# MAGIC A skipped search has no predicted filters. It counts as a miss for these five supported requests. A service exception stops collection so we can investigate it separately.

# COMMAND ----------

def filter_scores(outputs, expectations):
    predicted = outputs.get("filters") or {}
    matches = {key: predicted.get(key) == value for key, value in expectations.items()}
    return {**matches, "exact": all(matches.values())}


@scorer
def genre_accuracy(outputs, expectations) -> float:
    return float(filter_scores(outputs, expectations)["genre"])


@scorer
def instrument_accuracy(outputs, expectations) -> float:
    return float(filter_scores(outputs, expectations)["instrument"])


@scorer
def mood_accuracy(outputs, expectations) -> float:
    return float(filter_scores(outputs, expectations)["mood"])


@scorer
def exact_match(outputs, expectations) -> float:
    return float(filter_scores(outputs, expectations)["exact"])


@scorer
def search_latency_seconds(outputs) -> float:
    return float(outputs["latency_s"])


def score_cases(cases):
    report = []
    for case in cases:
        expected, actual = case["expectations"], case["outputs"]
        predicted = actual.get("filters") or {}
        scores = filter_scores(actual, expected)
        errors = [
            f"{key} expected {val}, got {predicted.get(key, 'missing')}"
            for key, val in expected.items() if not scores[key]
        ]
        report.append({
            "request": case["inputs"]["text"],
            "exact_match": scores["exact"],
            "differences": " | ".join(errors) or "OK",
            "latency_s": round(actual["latency_s"], 3),
        })
    display(pd.DataFrame(report))
    print(f"Exact matches: {sum(row['exact_match'] for row in report)}/{len(report)}")
    evaluation = mlflow.genai.evaluate(
        data=cases,
        scorers=[genre_accuracy, instrument_accuracy, mood_accuracy,
                 exact_match, search_latency_seconds],
    )
    mlflow.MlflowClient().set_tag(evaluation.run_id, "model_service", cases[0]["outputs"]["model"])
    print("Evaluation run:", evaluation.run_id)
    print(evaluation.metrics)
    return evaluation

# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 07 · Does rewriting help?
# MAGIC Run all once. This experiment makes one Llama request and up to four AI Search queries. It logs a run in your personal MLflow experiment and leaves the index and tables unchanged.
# MAGIC
# MAGIC We keep the listener's words and let Llama add up to two mood labels. This form of **query rewriting** is called **query expansion**. We compare each search mode against itself on the same pilot.

# COMMAND ----------

from time import perf_counter
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from pydantic import BaseModel, ConfigDict

MODEL = "system.ai.meta-llama-3-3-70b-instruct"
INDEX = "workspace.resonance.tracks_index"
ORIGINAL = "I want piano music that makes me feel nostalgic and reminds me of the past."
client = WorkspaceClient()
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/resonance-ai")

# Only bring back the small pilot's labels. Reject an unexpected snapshot.
labels = spark.sql("""
    SELECT p.track_id, s.instruments, s.moods
    FROM workspace.resonance.gold_search_pilot p
    JOIN workspace.resonance.silver_tracks s ON s.track_id = p.track_id
    LIMIT 1001
""").collect()
catalog = {r.track_id: (r.instruments, r.moods) for r in labels}
assert len(labels) == len(catalog) == 1000, "Check the pilot table size and unique IDs."
allowed = sorted({mood for _, moods in catalog.values() for mood in moods})
assert sum("piano" in i and "melancholic" in m for i, m in catalog.values()) == 6

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Expand the request once
# MAGIC Llama sees the request and the vocabulary. It never receives the six reference IDs or the evaluation rule. An empty list keeps the original request unchanged. To reuse a previous answer without calling Llama, set REPLAY_TAGS to the original list in its original order. Replay skips token and rewrite time logging.

# COMMAND ----------

class Expansion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tags: list[str]


def apply_tags(text, tags, vocabulary):
    if len(set(tags)) != len(tags) or not set(tags).issubset(vocabulary):
        raise ValueError(f"Duplicate or unknown tags: {tags}. Search stopped.")
    # Apply the same limit in live and replay runs, before looking at retrieval scores.
    if len(tags) > 2:
        print(f"Received {len(tags)} valid tags. Keeping the first two: {tags[:2]}")
    return " ".join([text, *tags[:2]])


def expand_query(api, text, vocabulary):
    instructions = (
        "Choose zero, one or two mood tags for a music catalog search. "
        "Return JSON with a single field tags, a list of distinct strings, best match first. "
        "Keep the listener's intent. Avoid adding a specific emotion when the "
        "request leaves it open. If nothing fits, return an empty list. "
        "Only use exact tags from this vocabulary: " + ", ".join(vocabulary)
    )
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": 80,
        "messages": [{"role": "system", "content": instructions},
                     {"role": "user", "content": text}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "expansion", "strict": True, "schema": Expansion.model_json_schema()
        }},
    }
    start = perf_counter()
    response = api.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body=body)
    elapsed = perf_counter() - start
    choices = response.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        raise ValueError("Incomplete rewrite. No search requests were made.")
    tags = Expansion.model_validate_json(choices[0]["message"]["content"]).tags
    return apply_tags(text, tags, vocabulary), elapsed, response.get("usage") or {}, tags


REPLAY_TAGS = None  # Optionally replace None with a list copied from a previous response.
if REPLAY_TAGS is None:
    expanded, rewrite_s, usage, proposed = expand_query(client, ORIGINAL, allowed)
    print(f"Llama: {rewrite_s:.3f} s | Tokens: {usage.get('total_tokens', 'unavailable')}")
else:
    proposed = Expansion(tags=REPLAY_TAGS).tags
    expanded = apply_tags(ORIGINAL, proposed, allowed)
    rewrite_s, usage = None, {}
    print("Replayed the supplied tags. Original timing and token usage are unavailable.")
print("Original:", ORIGINAL)
print("Expanded:", expanded)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Retrieve five tracks per method
# MAGIC Both variants use the same index and result limit. We alternate the order to reduce warm-up bias. If the text is unchanged, we skip duplicate calls.

# COMMAND ----------

def search_once(api, text, mode, metadata):
    start = perf_counter()
    response = api.vector_search_indexes.query_index(
        index_name=INDEX, query_text=text, query_type=mode,
        columns=["track_id", "artist_id", "search_text"], num_results=5,
    )
    elapsed = perf_counter() - start
    rows = response.result.data_array if response.result else None
    if not rows or len(rows) != 5:
        raise ValueError("Expected five hits. Check index status and sync.")
    names = [c.name for c in response.manifest.columns]
    hits = []
    for rank, row in enumerate(rows, 1):
        item = dict(zip(names, row, strict=True))
        track = item["track_id"]
        if track not in metadata:
            raise ValueError(f"Track {track} is outside the pilot. Check the index.")
        instruments, moods = metadata[track]
        hits.append({
            "rank": rank, "track_id": track, "artist_id": item["artist_id"],
            "piano": "piano" in instruments, "mood_present": bool(moods),
            "both_tags": "piano" in instruments and "melancholic" in moods,
            "description": item["search_text"],
        })
    if len({hit["track_id"] for hit in hits}) != 5:
        raise ValueError("Duplicate IDs in the top five. Check the index key.")
    return hits, elapsed


def compare(api, original, expanded, metadata):
    queries = {"original": original}
    if expanded != original:
        queries["expanded"] = expanded
    else:
        print("No tags added. Only the original query will run.")
    summary, details = [], []
    for mode in ("ANN", "HYBRID"):
        order = list(queries) if mode == "ANN" else list(reversed(queries))
        for variant in order:
            hits, seconds = search_once(api, queries[variant], mode, metadata)
            details.extend(dict(method=mode, variant=variant, **h) for h in hits)
            summary.append({
                "method": mode, "variant": variant,
                "piano": sum(h["piano"] for h in hits),
                "mood_present": sum(h["mood_present"] for h in hits),
                "both_tags": sum(h["both_tags"] for h in hits),
                "artists": len({h["artist_id"] for h in hits}),
                "search_s": round(seconds, 3),
            })
    return summary, details


summary, details = compare(client, ORIGINAL, expanded, catalog)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Read the comparison
# MAGIC Each count is out of five. **piano** checks the explicit instrument. **mood_present** measures annotation coverage. **both_tags** keeps the earlier piano + melancholic proxy. Nostalgia may also feel warm or joyful. Check whether the rewritten wording still fits.
# MAGIC
# MAGIC **search_s** includes the search request only. A live expanded search also incurs the Llama time printed above. One run cannot establish typical latency.

# COMMAND ----------

def show_report(summary, details):
    for mode in ("ANN", "HYBRID"):
        pair = {s["variant"]: s for s in summary if s["method"] == mode}
        if "expanded" in pair:
            a, b = pair["original"], pair["expanded"]
            print(f"{mode}: both tags {a['both_tags']}/5 -> {b['both_tags']}/5 | "
                  f"piano {a['piano']}/5 -> {b['piano']}/5")
    display(pd.DataFrame(summary).sort_values(["method", "variant"], ascending=[True, False]))
    display(pd.DataFrame(details).sort_values(["method", "variant", "rank"]))


show_report(summary, details)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Keep the evidence in MLflow
# MAGIC This cell logs the two texts, metrics, and ranked results. If logging fails, rerun only this cell. It makes no inference or retrieval calls.

# COMMAND ----------

with mlflow.start_run(run_name="piano-query-expansion", nested=mlflow.active_run() is not None) as run:
    mlflow.log_params({"model": MODEL, "index": INDEX, "top_k": 5,
                       "original": ORIGINAL, "expanded": expanded})
    mlflow.log_param("rewrite_source", "replay" if rewrite_s is None else "live")
    mlflow.log_dict({"proposed": proposed, "used": proposed[:2]}, "expansion.json")
    if rewrite_s is not None:
        mlflow.log_metric("rewrite_seconds", rewrite_s)
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if isinstance(usage.get(name), int):
            mlflow.log_metric("rewrite_" + name, usage[name])
    for item in summary:
        prefix = item["method"].lower() + "_" + item["variant"] + "_"
        mlflow.log_metrics({prefix + key: value for key, value in item.items()
                            if key not in ("variant", "method")})
    mlflow.log_dict({"summary": summary, "hits": details}, "retrieval.json")
    print("MLflow run:", run.info.run_id)

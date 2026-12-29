# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 09 · Ask for a track
# MAGIC Run all once with the existing pilot index online. Then edit just the last cell. Requests that pass the opening check start a fresh Hybrid search and use one Llama call if it finds candidates. Optional mood expansion adds one call. MLflow records the request, candidates and answer, so use public examples.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Connect the model, index and trace
# MAGIC A **trace** shows one request from start to finish. Each function marked with `@mlflow.trace` gets its own step inside that trace.

# COMMAND ----------

import json
import mlflow
from databricks.sdk import WorkspaceClient
from pydantic import BaseModel, ConfigDict

MODEL = "system.ai.meta-llama-3-3-70b-instruct"
INDEX = "workspace.resonance.tracks_index"
client = WorkspaceClient()
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/resonance-ai")


def ask_llama(instructions, payload, schema):
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": 200,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload)},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": schema.model_json_schema()
        }},
    }
    response = client.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body=body)
    choices = response.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        raise ValueError("Incomplete model response. No recommendation shown.")
    return schema.model_validate_json(choices[0]["message"]["content"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Search the catalog
# MAGIC **Hybrid search** combines meaning and keyword matches. For indirect requests like “piano that reminds me of the past”, you can try `expand=True` to add up to two mood tags. These hints affect retrieval only.

# COMMAND ----------

class Expansion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tags: list[str]


@mlflow.trace
def expand_query(request):
    rows = spark.sql("""
        SELECT DISTINCT explode(s.moods) AS mood
        FROM workspace.resonance.gold_search_pilot p
        JOIN workspace.resonance.silver_tracks s ON p.track_id = s.track_id
        ORDER BY mood
    """).collect()
    vocabulary = [row.mood for row in rows]
    tags = ask_llama(
        "Choose up to two distinct mood tags, best match first. Use an empty list if "
        "the listener leaves the mood open. Only use these labels: " + ", ".join(vocabulary),
        {"request": request}, Expansion,
    ).tags
    if len(set(tags)) != len(tags) or not set(tags).issubset(vocabulary):
        raise ValueError("Duplicate or unknown mood tag. Search stopped.")
    return " ".join([request, *tags[:2]])


@mlflow.trace
def retrieve_tracks(query):
    columns = ["track_id", "artist_id", "search_text"]
    response = client.vector_search_indexes.query_index(
        index_name=INDEX, query_text=query, query_type="HYBRID",
        columns=columns, num_results=5,
    )
    if not response.result or not response.result.data_array:
        return []
    names = [column.name for column in response.manifest.columns]
    tracks = []
    for row in response.result.data_array:
        item = dict(zip(names, row, strict=True))
        tracks.append({key: item[key] for key in columns})
    if len({r["track_id"] for r in tracks}) != len(tracks):
        raise ValueError("Duplicate track IDs. Check the index key.")
    return tracks

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Choose a track and check the evidence
# MAGIC Llama can decline if the candidates lack support. Python checks the ID and each cited tag against the selected record. You still judge whether the explanation fits the request.

# COMMAND ----------

class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    track_id: str
    tags: list[str]
    explanation: str


@mlflow.trace
def choose_track(request, tracks):
    pick = ask_llama(
        "Choose one supplied track that meets the listener's explicit requirements. "
        "Alternative rock can be tagged alternativerock or both alternative and rock. "
        "Copy its track_id and the exact individual tags supporting the request into tags. "
        "Give a one-sentence English explanation based only on those tags. "
        "Never infer titles, artist names, lyrics, tempo or arrangement. "
        "If no track fits, return an empty track_id, empty tags and empty explanation.",
        {"request": request, "tracks": tracks}, Pick,
    )
    if not pick.track_id:
        return None
    record = next((r for r in tracks if r["track_id"] == pick.track_id), None)
    if record is None:
        raise ValueError("Unknown track. Recommendation withheld.")
    # Notebook 05 separates groups with '. ' and individual tags with ', '.
    labels = {tag for group in record["search_text"].split(". ")
              for tag in group.partition(": ")[2].split(", ") if tag}
    if not pick.tags or not set(pick.tags).issubset(labels) or not pick.explanation.strip():
        raise ValueError("Missing explanation or unsupported citation. Recommendation withheld.")
    return {**pick.model_dump(), "artist_id": record["artist_id"], "evidence": record["search_text"]}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Connect the steps
# MAGIC A **guardrail** checks a requirement before we spend a search or model call. The catalog tells us which instruments appear, but we cannot tell when they enter or whether they play alone. This small rule covers common English phrases about song openings. It can miss paraphrases or treat an optional preference as required.

# COMMAND ----------

import re


@mlflow.trace
def check_opening(request):
    pattern = (
        r"\b(?:intros?|introductions?|(?:starts?|begins?|opens?)\s+with|"
        r"first\s+instrument\s+(?:(?:you|i|we)\s+hear|heard|to\s+(?:play|enter)))\b"
    )
    if re.search(pattern, request, re.IGNORECASE):
        return "These tags can't verify which instrument plays first or whether it plays alone."
    return None


@mlflow.trace
def recommend_music(request, expand=False):
    request = request.strip()
    if not request:
        raise ValueError("Enter a music request.")
    reason = check_opening(request)
    if reason:
        return {"query": None, "candidates": 0, "pick": None, "reason": reason}
    query = expand_query(request) if expand else request
    tracks = retrieve_tracks(query)
    pick = choose_track(request, tracks) if tracks else None
    return {"query": query, "candidates": len(tracks), "pick": pick, "reason": None}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Try a new request
# MAGIC Try the default request first. Then try “Find me an alternative rock song that starts with a solo piano intro.” Look for the shorter trace when the assistant abstains.

# COMMAND ----------

result = recommend_music("Find me a melancholic alternative rock track with piano.")
if result["query"] is not None:
    print("Search query:", result["query"])
    print("Candidates:", result["candidates"])
pick = result["pick"]
if pick:
    print(f"Audition {pick['track_id']} by {pick['artist_id']}.")
    print(pick["explanation"])
    print("Cited tags:", ", ".join(pick["tags"]))
    print("Evidence:", pick["evidence"])
elif result["reason"]:
    print("Search skipped.", result["reason"])
else:
    print("No supported recommendation among these candidates.")
print("MLflow trace:", mlflow.get_last_active_trace_id())

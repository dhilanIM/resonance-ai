# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 14 · Build a music agent
# MAGIC Run all once with the pilot index online and the Silver table available. Only the last cell starts the agent. A question costs at most three Llama requests, one Hybrid search and one profile query. MLflow records the question and evidence, so use public examples.
# MAGIC
# MAGIC **Agent loop** means we ask the model for an action, run a validated tool if requested and return its result to the model. The loop ends when the model answers or reaches a limit.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Reuse the tools
# MAGIC Search returns up to five candidates from the 1,000-track pilot. Profile counts cover the full catalog. Silver computes them during the request. After notebook 15 you can read the Gold snapshot instead. Each decorated function appears as a step in the MLflow trace.

# COMMAND ----------

import json
import re
import mlflow
from databricks.sdk import WorkspaceClient

MODEL = "system.ai.meta-llama-3-3-70b-instruct"
INDEX = "workspace.resonance.tracks_index"
client = WorkspaceClient()
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/resonance-ai")


@mlflow.trace
def search_tracks(query):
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


PROFILE_SQL = """
WITH tracks AS (
    SELECT genres, instruments
    FROM workspace.resonance.silver_tracks
    WHERE artist_id = :artist_id
), totals AS (
    SELECT COUNT(*) AS track_count,
           COUNT_IF(array_contains(instruments, 'piano')) AS piano_tracks
    FROM tracks
), tags AS (
    SELECT explode(array_distinct(genres)) AS genre FROM tracks
), top_genres AS (
    SELECT genre, COUNT(*) AS tag_count
    FROM tags GROUP BY genre
    ORDER BY tag_count DESC, genre LIMIT 3
)
SELECT track_count, piano_tracks, genre, tag_count
FROM totals LEFT JOIN top_genres ON TRUE
ORDER BY tag_count DESC, genre
"""


GOLD_PROFILE_SQL = """
SELECT track_count, piano_tracks, top_genres
FROM workspace.resonance.gold_artist_profiles
WHERE artist_id = :artist_id
"""


@mlflow.trace
def get_artist_profile(artist_id: str, profile_source="silver"):
    if not isinstance(artist_id, str) or not re.fullmatch(r"artist_[0-9]{6}", artist_id):
        raise ValueError("Expected an artist ID like artist_466654.")
    if profile_source == "gold":
        rows = spark.sql(GOLD_PROFILE_SQL, args={"artist_id": artist_id}).collect()
        if not rows:
            return {"artist_id": artist_id, "tracks": 0, "piano_tracks": 0, "top_genres": {}}
        row = rows[0]
        return {
            "artist_id": artist_id,
            "tracks": row.track_count,
            "piano_tracks": row.piano_tracks,
            "top_genres": {tag["genre"]: tag["tag_count"] for tag in (row.top_genres or [])},
        }
    if profile_source != "silver":
        raise ValueError("Choose silver or gold.")
    rows = spark.sql(PROFILE_SQL, args={"artist_id": artist_id}).collect()
    return {
        "artist_id": artist_id,
        "tracks": rows[0].track_count,
        "piano_tracks": rows[0].piano_tracks,
        "top_genres": {r.genre: r.tag_count for r in rows if r.genre is not None},
    }


@mlflow.trace
def check_opening(request):
    pattern = (
        r"\b(?:intros?|introductions?|(?:starts?|begins?|opens?)\s+with|"
        r"first\s+instrument\s+(?:(?:you|i|we)\s+hear|heard|to\s+(?:play|enter)))\b"
    )
    if re.search(pattern, request, re.IGNORECASE):
        return "These tags can't verify which instrument plays first or whether it plays alone."
    return None

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Ask for one action at a time
# MAGIC **auto** lets Llama request a tool or answer directly. On the final turn Python switches to **none** so the model can only answer. We keep the finish reason visible if a response is incomplete.

# COMMAND ----------

def tool_schema(name, description, argument):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {argument: {"type": "string"}},
                       "required": [argument]},
    }}


TOOLS = [
    tool_schema("search_tracks", "Find candidate tracks by genre, mood or instrument. "
                "Use a short music search phrase. Returns track IDs, artist IDs and tags.", "query"),
    tool_schema("get_artist_profile", "Look up one artist's catalog track count, piano tag count "
                "and top genres. Copy an exact artist ID from the request or search results.", "artist_id"),
]

INSTRUCTIONS = """You are a music catalog assistant. Answer in at most three short English sentences.
Answer general music questions directly. For catalog facts use only the tools. Use one tool at a time,
at most once each. For discovery, search first and choose a track supported by the tags.
For artist statistics use get_artist_profile with the selected artist_id. Never estimate counts from
the search hits. Include the selected track and artist IDs when recommending a track.
If evidence is missing, explain the gap. Never invent titles, names, instrument timing or popularity."""


@mlflow.trace
def next_action(messages, allow_tools):
    response = client.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body={
        "model": MODEL, "temperature": 0, "max_tokens": 320,
        "messages": messages, "tools": TOOLS, "tool_choice": "auto" if allow_tools else "none",
    })
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("No choices returned.")
    reason = choices[0].get("finish_reason")
    message = choices[0].get("message") or {}
    calls = message.get("tool_calls") or []
    if reason not in ("stop", "tool_calls"):
        raise ValueError(f"Incomplete response with finish_reason={reason!r}.")
    if calls:
        if not allow_tools or len(calls) != 1:
            raise ValueError("Unexpected tool call. Only one action is allowed per tool turn.")
        return {"role": "assistant", "tool_calls": calls}
    text = (message.get("content") or "").strip()
    if reason != "stop" or not text:
        raise ValueError("Expected an answer or a complete tool request.")
    return {"role": "assistant", "content": text}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Validate requests and run the loop
# MAGIC The model proposes an action. Python controls the available functions and checks the arguments. A profile lookup must use an ID supplied by the listener or returned by search. Each question starts with a fresh message history.

# COMMAND ----------

def run_tool(call, known_artists, used, profile_source="silver"):
    if call.get("type") != "function" or not call.get("id"):
        raise ValueError("Expected a function call with an ID.")
    function = call["function"]
    name = function["name"]
    if name in used:
        raise ValueError(f"Repeated tool request blocked: {name}.")
    args = function.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Expected a JSON object for tool arguments.")
    if name == "search_tracks" and set(args) == {"query"}:
        query = args["query"]
        if isinstance(query, str) and 0 < len(query.strip()) <= 300:
            return search_tracks(query.strip())
    if name == "get_artist_profile" and set(args) == {"artist_id"}:
        artist = args["artist_id"]
        if isinstance(artist, str) and artist in known_artists:
            return get_artist_profile(artist, profile_source=profile_source)
    raise ValueError(f"Unknown tool, invalid arguments or unverified artist ID for {name}.")


@mlflow.trace
def music_agent(question, profile_source="silver"):
    if profile_source not in ("silver", "gold"):
        raise ValueError("Choose silver or gold.")
    question = question.strip()
    if not question:
        raise ValueError("Enter a music question.")
    reason = check_opening(question)
    if reason:
        return {"answer": reason, "evidence": {}, "model_calls": 0}

    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": question}]
    known_artists = set(re.findall(r"\bartist_[0-9]{6}\b", question))
    evidence = {}
    call_ids = set()
    for turn in range(1, 4):
        action = next_action(messages.copy(), allow_tools=turn < 3)
        if "tool_calls" not in action:
            return {"answer": action["content"], "evidence": evidence, "model_calls": turn}

        call = action["tool_calls"][0]
        if call.get("id") in call_ids:
            raise ValueError("Duplicate tool call ID.")
        result = run_tool(call, known_artists, evidence, profile_source=profile_source)
        name = call["function"]["name"]
        print(f"Turn {turn} | {name} | {call['function']['arguments']}")
        evidence[name] = result
        call_ids.add(call["id"])
        if name == "search_tracks":
            known_artists.update(track["artist_id"] for track in result)
        messages.append(action)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Ask a question that needs both tools
# MAGIC Check the path and the evidence. Did the agent select an artist returned by search? Compare the artist ID and piano count with the final answer. The model writes the answer, so review the claims against the records.
# MAGIC
# MAGIC After notebook 15, set PROFILE_SOURCE to "gold" to try precomputed profiles. Python controls this setting. Llama sees the same tools and receives the same profile fields. The wall clock includes the entire agent loop and tracing overhead. Compare runs only when the tool path and artist match.

# COMMAND ----------

from time import perf_counter

PROFILE_SOURCE = "silver"  # Change to "gold" after notebook 15.
question = ("Find one alternative rock track with piano. Give me the track ID and artist ID, "
            "then check the artist's profile and tell me how many of their catalog tracks are tagged piano.")
started = perf_counter()
result = music_agent(question, profile_source=PROFILE_SOURCE)
elapsed = perf_counter() - started
profile = result["evidence"].get("get_artist_profile")
print("Profile source:", PROFILE_SOURCE if profile is not None else "No profile lookup")
print(f"End-to-end latency: {elapsed:.3f} s")
print("Answer:", result["answer"])
print("Model calls:", result["model_calls"])
print("Tool path:", " -> ".join(result["evidence"]) or "No tools")
print("MLflow trace:", mlflow.get_last_active_trace_id())
print("Evidence:", json.dumps(result["evidence"], indent=2))

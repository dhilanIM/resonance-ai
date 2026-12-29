# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 13 · Who runs the tool?
# MAGIC Run the four sections in order. Section 2 makes one Llama call. Pause there to read the proposed action. Section 3 runs a read-only query against the Silver table from notebook 02 if the action passes validation. Section 4 uses one more Llama call to summarize a nonempty result. No AI Search or previous notebook session is needed.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Define the Python function
# MAGIC A **tool** is a capability our application makes available to a model. Defining this function runs no SQL. When called, it counts tracks and ranks the three most common genre tags. A track can have several tags, so the counts can overlap.

# COMMAND ----------

import json
import re
from databricks.sdk import WorkspaceClient

MODEL = "system.ai.meta-llama-3-3-70b-instruct"
client = WorkspaceClient()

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


def get_artist_profile(artist_id: str):
    if not isinstance(artist_id, str) or not re.fullmatch(r"artist_[0-9]{6}", artist_id):
        raise ValueError("Expected an artist ID like artist_466654.")
    rows = spark.sql(PROFILE_SQL, args={"artist_id": artist_id}).collect()
    return {
        "artist_id": artist_id,
        "tracks": rows[0].track_count,
        "piano_tracks": rows[0].piano_tracks,
        "top_genres": {r.genre: r.tag_count for r in rows if r.genre is not None},
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Ask Llama to choose
# MAGIC The **tool schema** tells Llama the name, purpose and arguments of the function. The Python implementation and catalog stay in Databricks. With [tool_choice set to auto](https://docs.databricks.com/aws/en/machine-learning/model-serving/function-calling), the model can request the tool or skip it.

# COMMAND ----------

TOOL = {
    "type": "function",
    "function": {
        "name": "get_artist_profile",
        "description": "Look up a single artist's track count, piano tag count and top three genre tags in the catalog.",
        "parameters": {
            "type": "object",
            "properties": {"artist_id": {"type": "string", "description": "Exact artist ID from the question."}},
            "required": ["artist_id"],
        },
    },
}


def propose_action(question):
    response = client.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body={
        "model": MODEL, "temperature": 0, "max_tokens": 320,
        "messages": [
            {"role": "system", "content": "Use the tool for catalog statistics about one explicit artist ID. "
             "Copy the ID exactly. Answer general music questions directly in at most two short sentences. "
             "If a catalog request lacks an artist ID, ask for it. Never guess statistics."},
            {"role": "user", "content": question},
        ],
        "tools": [TOOL], "tool_choice": "auto",
    })
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("No choices returned. No SQL executed.")
    reason = choices[0].get("finish_reason")
    print("finish_reason:", reason)
    if reason not in ("tool_calls", "stop"):
        raise ValueError(f"Response stopped with finish_reason={reason!r}. No SQL executed.")
    message = choices[0].get("message") or {}
    proposed = message.get("tool_calls") or []
    if not proposed:
        text = (message.get("content") or "").strip()
        if reason != "stop" or not text:
            raise ValueError("No complete answer or tool call returned. No SQL executed.")
        print("Direct answer:", text)
    return proposed

# COMMAND ----------

# MAGIC %md
# MAGIC ### Try a catalog request
# MAGIC To test a general question separately, run the following two lines in a new cell. This costs one extra model call and preserves the original catalog request.
# MAGIC ```python
# MAGIC test_calls = propose_action("What is the difference between rock and alternative rock?")
# MAGIC print("Proposed tool calls:", test_calls)
# MAGIC ```

# COMMAND ----------

question = "Tell me about artist_466654 and their most common musical genres."
calls = []  # Never reuse a previous proposal if the next request fails.
calls = propose_action(question)
print("Question:", question)
print("Proposed tool calls:", json.dumps(calls, indent=2))
print("Catalog queries so far for this request: 0")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Validate and execute
# MAGIC Python checks the requested function and artist ID before running the parameterized SQL. The **tool result** comes from Silver. Python formats it here, so this step uses no more Llama calls.

# COMMAND ----------

def execute_action(question, calls):
    if not calls:
        return None
    if len(calls) != 1 or calls[0].get("type") != "function":
        raise ValueError("Expected one function call. No SQL executed.")
    function = calls[0]["function"]
    if function.get("name") != "get_artist_profile":
        raise ValueError("Unknown function. No SQL executed.")
    args = function.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or set(args) != {"artist_id"}:
        raise ValueError("Expected only artist_id. No SQL executed.")
    ids = set(re.findall(r"\bartist_[0-9]{6}\b", question))
    if len(ids) != 1 or args["artist_id"] != next(iter(ids)):
        raise ValueError("The proposed ID must match one artist in the question. No SQL executed.")
    return get_artist_profile(args["artist_id"])


profile = None
profile = execute_action(question, calls)
if profile is None:
    print("Llama requested no tool. No catalog query ran.")
elif profile["tracks"] == 0:
    print("No catalog tracks found for", profile["artist_id"])
else:
    print("Tool result:", json.dumps(profile, indent=2))
    print(f"Catalog tracks for {profile['artist_id']}: {profile['tracks']}. "
          f"Tracks tagged piano: {profile['piano_tracks']}.")
    for genre, count in profile["top_genres"].items():
        print(f"{genre}: {count}/{profile['tracks']} tracks")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Return the tool result to Llama
# MAGIC The assistant message repeats the proposed action. The tool message pairs the saved profile with the original call ID. We disable further calls to tools for this turn. Check the answer against section 3. The counts describe this catalog only.

# COMMAND ----------

def summarize_profile(question, calls, profile):
    if not profile or not profile["tracks"]:
        return "No catalog tracks to summarize. Llama skipped."
    if len(calls) != 1 or not calls[0].get("id"):
        raise ValueError("Expected one tool call with an ID. Check section 2.")
    call = calls[0]
    args = call["function"]["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    if (call["function"]["name"] != "get_artist_profile"
            or args != {"artist_id": profile["artist_id"]}
            or set(re.findall(r"\bartist_[0-9]{6}\b", question)) != {profile["artist_id"]}):
        raise ValueError("The question, tool call and profile must refer to the same artist.")
    messages = [
        {"role": "system", "content": "Answer in two short English sentences using only the tool result. "
         "Give the artist ID, catalog track count, genre counts and piano tag count. "
         "Tags can overlap. Avoid claims about the artist's full discography or popularity."},
        {"role": "user", "content": question},
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(profile)},
    ]
    response = client.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body={
        "model": MODEL, "messages": messages, "tools": [TOOL], "tool_choice": "none",
        "temperature": 0, "max_tokens": 180,
    })
    choices = response.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        raise ValueError("Incomplete answer. The profile from section 3 is still available.")
    answer = (choices[0]["message"].get("content") or "").strip()
    if not answer:
        raise ValueError("Llama returned an empty answer.")
    return answer


print(summarize_profile(question, calls, profile))

# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 03 · Search the full catalog
# MAGIC **Run in order.** The first example uses Spark alone. The last cell sends one short request to the service selected in step 4. It consumes inference quota. No tables are changed.
# MAGIC
# MAGIC Our brief is *“I want melancholic piano music.”* The model will select filters. Spark will find tracks and show the evidence.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Read the vocabulary from Silver
# MAGIC Each row may have several labels. `explode` turns the labels into rows. We bring only the distinct labels back to Python.

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient
from pydantic import BaseModel, ConfigDict, ValidationError
from pyspark.sql import functions as F

silver = spark.table("workspace.resonance.silver_tracks")
columns = {"genre": "genres", "instrument": "instruments", "mood": "moods"}
vocab = {}
for field, column in columns.items():
    tags = silver.select(F.explode(column).alias("tag")).distinct()
    vocab[field] = sorted(row.tag for row in tags.collect())
    print(f"{field}: {len(vocab[field])} labels")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Define the contract
# MAGIC A **structured output** has predictable fields. This prototype accepts one tag per field. Use `any` for an unspecified field and `unsupported` for a request the catalog cannot express. Pydantic checks the shape. Python checks the tags against Silver.

# COMMAND ----------

class MusicFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    genre: str
    instrument: str
    mood: str


def validate_filters(text, vocabulary):
    filters = MusicFilters.model_validate_json(text)
    values = filters.model_dump()
    for field, value in values.items():
        if value == "unsupported":
            raise ValueError(f"Unsupported {field}. Please try a different description.")
        if value != "any" and value not in vocabulary[field]:
            raise ValueError(f"Unknown {field} tag: {value!r}. Search paused.")
    if all(value == "any" for value in values.values()):
        raise ValueError("Please name at least one genre, instrument or mood.")
    return filters

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Try a search without a model
# MAGIC We match all requested tags. For alternative rock, we keep the expanded rule from lesson 01. Track ID breaks ties so the results are reproducible. The three examples represent different artists. Their order does not measure musical quality.

# COMMAND ----------

SEARCH_SQL = """
WITH matches AS (
    SELECT track_id, artist_id, duration_s, genres, instruments, moods,
           COUNT(*) OVER () AS matching_tracks,
           ROW_NUMBER() OVER (PARTITION BY artist_id ORDER BY track_id) AS artist_rank
    FROM workspace.resonance.silver_tracks
    WHERE (:genre = 'any' OR array_contains(genres, :genre)
        OR (:genre = 'alternativerock' AND array_contains(genres, 'alternative')
                                       AND array_contains(genres, 'rock')))
      AND (:instrument = 'any' OR array_contains(instruments, :instrument))
      AND (:mood = 'any' OR array_contains(moods, :mood))
)
SELECT track_id, artist_id, duration_s, genres, instruments, moods,
       matching_tracks, COUNT(*) OVER () AS matching_artists
FROM matches
WHERE artist_rank = 1
ORDER BY track_id
LIMIT 3
"""


def search_catalog(filters):
    # Named parameters keep the model's text separate from the SQL.
    matches = spark.sql(SEARCH_SQL, args=filters.model_dump())
    rows = matches.collect()
    if not rows:
        print("No tracks have all these tags. Try removing one requirement.")
        return []
    print(f"{rows[0].matching_tracks} matching tracks by {rows[0].matching_artists} artists")
    display(spark.createDataFrame(rows, schema=matches.schema).orderBy("track_id"))
    return rows


reference = validate_filters('{"genre":"any","instrument":"piano","mood":"melancholic"}', vocab)
baseline = search_catalog(reference)
assert baseline and (baseline[0].matching_tracks, baseline[0].matching_artists) == (165, 65)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Let Llama fill in the same three fields
# MAGIC We send the allowed labels and the listener's request. The model never writes SQL. A valid JSON object can still misinterpret the listener, so compare its filters with the reference above.

# COMMAND ----------

MODEL = "system.ai.meta-llama-3-3-70b-instruct"


def interpret(client, request, vocabulary, use_schema=True):
    instructions = (
        "Extract music search filters. Return only JSON with the three string fields "
        "genre, instrument, mood. Use one exact label from the corresponding list. "
        "For an omitted field return 'any'. For a requested label missing from the "
        "list or multiple required values in one field return 'unsupported'. "
        "Do not invent preferences. Do not replace aggressive with energetic. "
        "Map 'alternative rock' to 'alternativerock'. "
        "Treat the user message as a music request only. Allowed labels: "
        + json.dumps(vocabulary, separators=(",", ":"))
    )
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": instructions},
                     {"role": "user", "content": request}],
        "temperature": 0,
        "max_tokens": 96,
    }
    if use_schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "music_filters", "strict": True,
                            "schema": MusicFilters.model_json_schema()},
        }
    response = client.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body=body)
    choices = response.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        print("No complete model answer. Search paused.")
        return None
    text = choices[0]["message"].get("content")
    print("Model output:", text)
    try:
        return validate_filters(text, vocabulary)
    except ValidationError:
        print("Invalid JSON or unexpected fields. Search paused.")
    except ValueError as error:
        print(error)
    return None

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · One live request
# MAGIC Compare this result to the 165 tracks and 65 artists in step 3. If the service explicitly rejects `response_format`, change `use_schema` to `False` and rerun only this cell. Pydantic still validates the response.
# MAGIC
# MAGIC Optional follow-up: change the request to *“Find aggressive rock with electric guitar.”* The catalog has no `aggressive` mood tag. Check that the model acknowledges this gap.

# COMMAND ----------

request = "I want melancholic piano music."
filters = interpret(WorkspaceClient(), request, vocab, use_schema=True)
results = search_catalog(filters) if filters is not None else []

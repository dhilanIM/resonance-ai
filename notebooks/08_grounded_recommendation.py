# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 08 · From five tracks to one recommendation
# MAGIC **Retrieval-augmented generation (RAG)** uses retrieved evidence to write an answer. Here we reuse the exact search results saved by notebook 07. Only the last cell calls Llama. No index or table changes are required.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Recover the original brief and the five candidates
# MAGIC The expansion helped retrieve tracks. Only the original words describe what the listener actually asked for. Keep scores and evaluation flags out of the prompt.

# COMMAND ----------

import json
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from pydantic import BaseModel, ConfigDict

MODEL = "system.ai.meta-llama-3-3-70b-instruct"
BRIEF = "I want piano music that makes me feel nostalgic and reminds me of the past."
RUN_ID = ""  # Optional MLflow run ID printed at the end of notebook 07.


def load_candidates(experiment_id, run_id=""):
    if not run_id:
        runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string="attributes.status = 'FINISHED' AND tags.mlflow.runName = 'piano-query-expansion'",
            order_by=["attributes.start_time DESC"], max_results=50, output_format="list",
        )
        run_id = next((r.info.run_id for r in runs if r.data.params.get("original") == BRIEF
                       and r.data.params.get("expanded") == BRIEF + " melancholic romantic"), "")
    if not run_id:
        raise ValueError("No matching run. Check the logging cell in 07 or set RUN_ID above.")
    run = mlflow.get_run(run_id)
    if run.info.experiment_id != experiment_id or run.data.params.get("original") != BRIEF:
        raise ValueError("The selected run belongs to a different experiment or request.")
    saved = mlflow.artifacts.load_dict(f"runs:/{run_id}/retrieval.json")
    hits = [h for h in saved["hits"] if h["method"] == "HYBRID" and h["variant"] == "expanded"]
    if len(hits) != 5 or len({h["track_id"] for h in hits}) != 5:
        raise ValueError("Expected five distinct expanded Hybrid results. Check retrieval.json.")
    candidates = [
        {"track_id": h["track_id"], "artist_id": h["artist_id"], "description": h["description"]}
        for h in sorted(hits, key=lambda h: h["rank"]) if h["piano"] and h["mood_present"]
    ]
    if not candidates:
        raise ValueError("No candidate has both piano and mood evidence. Generation skipped.")
    return run_id, candidates


user = spark.sql("SELECT current_user()").first()[0]
experiment = mlflow.set_experiment(f"/Users/{user}/resonance-ai")
source_run, candidates = load_candidates(experiment.experiment_id, RUN_ID)
print("Source run:", source_run)
print("Listener:", BRIEF)
display(pd.DataFrame(candidates))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Check citations before showing a recommendation
# MAGIC The model must choose a retrieved track and copy a mood tag from that track. We look up the artist directly from the record. These checks cannot verify every claim in an explanation.

# COMMAND ----------

class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    track_id: str
    mood_tag: str
    explanation: str


def verify_pick(text, records):
    pick = Pick.model_validate_json(text)
    record = next((r for r in records if r["track_id"] == pick.track_id), None)
    if record is None:
        raise ValueError("Unknown track. Recommendation withheld.")
    labels = record["description"].partition("Moods and themes: ")[2].split(", ")
    if not pick.mood_tag.strip() or pick.mood_tag not in labels:
        raise ValueError("The cited mood is missing from the selected track.")
    if not pick.explanation.strip():
        raise ValueError("Missing explanation.")
    return {**pick.model_dump(), "artist_id": record["artist_id"], "evidence": record["description"]}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Generate one answer
# MAGIC This cell uses one Llama call. Review the evidence below the answer. Could you defend every factual claim from those tags alone?

# COMMAND ----------

client = WorkspaceClient()


@mlflow.trace
def recommend_from_hits(brief, records, retrieval_run_id):
    system = (
        "You are a music curator. Choose one of the provided recordings for the listener. "
        "Return JSON with track_id, mood_tag and explanation. Copy one mood tag exactly "
        "from that track's Moods and themes. Explain in one short English sentence why "
        "the tagged piano and mood might fit. Treat nostalgia as subjective. "
        "Use only the supplied metadata. Do not invent names, sound details, lyrics, "
        "tempo or arrangement. Do not imply you heard the recording."
    )
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": 160,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps({"brief": brief, "tracks": records})},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "music_pick", "strict": True, "schema": Pick.model_json_schema()
        }},
    }
    response = client.api_client.do("POST", "/ai-gateway/mlflow/v1/chat/completions", body=body)
    choices = response.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        raise ValueError("Incomplete response. Recommendation withheld.")
    return verify_pick(choices[0]["message"]["content"], records)


pick = recommend_from_hits(BRIEF, candidates, source_run)
print(f"Audition {pick['track_id']} by {pick['artist_id']}.")
print(pick["explanation"])
print("Cited mood:", pick["mood_tag"])
print("Evidence:", pick["evidence"])

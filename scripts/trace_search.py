# Paste this into one Python cell at the end of 03_music_search.
import mlflow

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/resonance-ai")
client = WorkspaceClient()


@mlflow.trace
def extract_filters(text):
    parsed = interpret(client, text, vocab, use_schema=True)
    return parsed.model_dump() if parsed else None


@mlflow.trace
def retrieve_tracks(params):
    rows = spark.sql(SEARCH_SQL, args=params).collect()
    return {
        "tracks": rows[0].matching_tracks if rows else 0,
        "artists": rows[0].matching_artists if rows else 0,
        "examples": [row.track_id for row in rows],
    }


@mlflow.trace
def music_search(text):
    params = extract_filters(text)
    if params is None:
        return {"status": "search_skipped"}
    return {"filters": params, **retrieve_tracks(params)}


result = music_search("I want melancholic piano music.")
print(result)
print("Trace ID:", mlflow.get_last_active_trace_id())
print("Matches baseline:", result.get("filters") == reference.model_dump()
      and (result.get("tracks"), result.get("artists")) == (165, 65))

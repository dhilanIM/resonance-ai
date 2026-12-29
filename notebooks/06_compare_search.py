# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 06 · What did vector search find?
# MAGIC Run in order. This notebook reads the same 1,000 tracks for each method. It makes two AI Search requests using the embedding model attached to the index. It does not call Llama, rebuild the index or write tables.
# MAGIC
# MAGIC **Question** · Which tracks would you audition for a melancholic piano playlist?

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Find tracks with both labels
# MAGIC Use Silver for the original arrays and the pilot table to restrict the comparison to indexed tracks. The full catalog contains 165 matches. This pilot should contain six.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
import pandas as pd

INDEX = "workspace.resonance.tracks_index"
query = "I want melancholic piano music."

baseline_sql = """
SELECT p.track_id, p.artist_id, p.search_text
FROM workspace.resonance.gold_search_pilot p
JOIN workspace.resonance.silver_tracks s ON p.track_id = s.track_id
WHERE array_contains(s.instruments, 'piano')
  AND array_contains(s.moods, 'melancholic')
ORDER BY p.track_id
"""
baseline = spark.sql(baseline_sql).collect()
reference_ids = {row.track_id for row in baseline}
print(f"Exact matches in pilot: {len(reference_ids)}")
assert len(reference_ids) == 6, "Check the pilot and Silver tables before comparing."
display(pd.DataFrame([r.asDict() for r in baseline]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Search by meaning
# MAGIC An **embedding** is a list of numbers that represents text. Databricks embeds your query using the model configured for this index. ANN stands for *approximate nearest neighbor*. It looks for nearby track descriptions in that vector space.
# MAGIC
# MAGIC The SDK calls the service `vector_search_indexes` for compatibility. The response manifest names the columns in each result row. Rank 1 is the first result.

# COMMAND ----------

client = WorkspaceClient()


def top_five(client, text, mode):
    response = client.vector_search_indexes.query_index(
        index_name=INDEX,
        columns=["track_id", "artist_id", "search_text"],
        query_text=text,
        query_type=mode,
        num_results=5,
    )
    rows = response.result.data_array if response.result else None
    if not rows:
        raise ValueError("No results. Check the index name, status and latest sync.")
    names = [column.name for column in response.manifest.columns]
    hits = pd.DataFrame(rows, columns=names)
    hits.insert(0, "rank", range(1, len(hits) + 1))
    hits["both_tags"] = hits["track_id"].isin(reference_ids)
    if "score" in hits:
        hits["score"] = pd.to_numeric(hits["score"]).round(4)
    return hits


ann = top_five(client, query, "ANN")
display(ann)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Add keyword matching
# MAGIC Hybrid search combines keyword and vector rankings. Compare the returned tracks and their positions. Each mode calculates its scores differently, so comparing raw scores between modes is misleading.

# COMMAND ----------

hybrid = top_five(client, query, "HYBRID")
display(hybrid)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Compare the results without making more requests
# MAGIC **both_tags** means the catalog explicitly lists both piano and melancholic. A missing label leaves the actual sound uncertain. Check the descriptions for interesting near matches. Neither mode has listened to the recordings.

# COMMAND ----------

for mode, hits in [("ANN", ann), ("HYBRID", hybrid)]:
    print(f"{mode}: {hits['both_tags'].sum()}/{len(hits)} results have both tags.")
shared = set(ann["track_id"]) & set(hybrid["track_id"])
print(f"Tracks returned by both methods: {len(shared)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Inspect the differences
# MAGIC A blank rank means the track was absent from that top five. Read the descriptions of the ANN-only tracks. Could any still fit the request despite missing a tag?

# COMMAND ----------

combined = pd.concat([ann.assign(method="ANN"), hybrid.assign(method="HYBRID")])
ranks = combined.pivot(index="track_id", columns="method", values="rank")
details = combined.drop_duplicates("track_id").set_index("track_id")
comparison = ranks.join(details[["both_tags", "search_text"]]).sort_values(["HYBRID", "ANN"])
display(comparison.reset_index())
print("Labeled tracks missed by both:", sorted(reference_ids - set(ranks.index)))

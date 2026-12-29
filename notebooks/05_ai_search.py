# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 05 · Prepare a search index
# MAGIC Run all cells once. This creates one small Delta table from Silver and checks it. You will create the index separately in the UI. No model calls are made here.
# MAGIC
# MAGIC A search endpoint serves queries. An index organizes the records to search. The embedding model needs a text column, so we combine each track's labels into a short description. Only known tags appear. We have no information about the order of instruments in a recording.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Keep our 41 piano tracks and add 959 other tracks
# MAGIC A repeatable sample lets us test new searches without embedding the full catalog. The hash spreads the remaining choices across track IDs. Change Data Feed lets a Standard endpoint pick up changes to the source table.

# COMMAND ----------

spark.sql("""
CREATE TABLE IF NOT EXISTS workspace.resonance.gold_search_pilot
USING DELTA
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
AS
SELECT s.track_id, s.artist_id, s.duration_s,
       concat_ws('. ',
           CASE WHEN size(s.genres) > 0 THEN concat('Genres: ', concat_ws(', ', s.genres)) END,
           CASE WHEN size(s.instruments) > 0 THEN concat('Instruments: ', concat_ws(', ', s.instruments)) END,
           CASE WHEN size(s.moods) > 0 THEN concat('Moods and themes: ', concat_ws(', ', s.moods)) END
       ) AS search_text
FROM workspace.resonance.silver_tracks AS s
LEFT JOIN workspace.resonance.gold_piano_rock AS p ON s.track_id = p.track_id
ORDER BY CASE WHEN p.track_id IS NOT NULL THEN 0 ELSE 1 END, sha2(s.track_id, 256), s.track_id
LIMIT 1000
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Check the primary key and text before creating the index
# MAGIC Repeating the notebook preserves the existing pilot table. Stop if a check fails.

# COMMAND ----------

stats = spark.sql("""
SELECT count(*) AS tracks, count(DISTINCT s.track_id) AS unique_ids,
       count(p.track_id) AS original_tracks,
       count_if(s.search_text IS NULL OR trim(s.search_text) = '') AS missing_text
FROM workspace.resonance.gold_search_pilot AS s
LEFT JOIN workspace.resonance.gold_piano_rock AS p ON s.track_id = p.track_id
""").first()
print(stats)
assert tuple(stats) == (1000, 1000, 41, 0), "Check the pilot before indexing."

display(spark.sql("""
SELECT track_id, search_text FROM workspace.resonance.gold_search_pilot
ORDER BY CASE WHEN track_id = 'track_1387752' THEN 0 ELSE 1 END, track_id
LIMIT 5
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Create the index in Databricks
# MAGIC Open Compute → AI Search → resonance-search → Create index. Select source table `workspace.resonance.gold_search_pilot`, name `workspace.resonance.tracks_index`, key `track_id`, Hybrid, Compute embeddings on `search_text`, and Triggered sync. Use the default managed embedding model if available. Skip saving a separate embedding table.
# MAGIC
# MAGIC The sample favors piano and alternative rock. It is useful for a first check. Comparing retrieval methods requires running them against the same sample.

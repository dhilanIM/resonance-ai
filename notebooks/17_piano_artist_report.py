# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 17 · Which artists have the most alternative rock tracks with piano?
# MAGIC Run this read-only notebook as task `piano_artist_report` after `validate_catalog` succeeds. Lakeflow Jobs controls the order. This task reads the Silver tracks and Gold profiles directly, so it needs no variables from task 16.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Rank artists using two kinds of evidence
# MAGIC Count tracks that carry both piano and alternative rock tags. Break ties by the share of the artist's entire catalog tagged piano, then artist ID. The example track is the lowest matching ID for each artist. Tags can overlap and do not establish how prominent the piano is.

# COMMAND ----------

REPORT_SQL = """
WITH matches AS (
    SELECT artist_id, COUNT(*) AS matching_tracks, MIN(track_id) AS example_track
    FROM workspace.resonance.silver_tracks
    WHERE array_contains(instruments, 'piano')
      AND (array_contains(genres, 'alternativerock')
           OR (array_contains(genres, 'alternative') AND array_contains(genres, 'rock')))
    GROUP BY artist_id
), ranked AS (
    SELECT m.artist_id, m.matching_tracks, m.example_track,
           p.piano_tracks, p.track_count, 100.0 * p.piano_tracks / p.track_count AS piano_pct,
           COUNT(*) OVER () AS matching_artists,
           SUM(m.matching_tracks) OVER () AS total_matches
    FROM matches m
    JOIN workspace.resonance.gold_artist_profiles p ON p.artist_id = m.artist_id
)
SELECT artist_id, matching_tracks, example_track, piano_tracks, track_count,
       ROUND(piano_pct, 1) AS catalog_piano_pct, matching_artists, total_matches
FROM ranked
ORDER BY matching_tracks DESC, piano_pct DESC, artist_id
LIMIT 5
"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Check the report against the original sample
# MAGIC The counts cover the full matching set before the top-five limit. The percentage uses all piano-tagged tracks by that artist, across genres.

# COMMAND ----------

rows = spark.sql(REPORT_SQL).collect()
if not rows or (rows[0].total_matches, rows[0].matching_artists) != (41, 29):
    raise ValueError("Expected the 41 tracks and 29 artists from the original piano rock sample.")
print(f"Report ready | {rows[0].total_matches} matching tracks | {rows[0].matching_artists} artists")
for rank, row in enumerate(rows, 1):
    print(f"{rank}. {row.artist_id} | {row.matching_tracks} matches | "
          f"piano across genres: {row.piano_tracks}/{row.track_count} ({row.catalog_piano_pct}%) | "
          f"example: {row.example_track}")

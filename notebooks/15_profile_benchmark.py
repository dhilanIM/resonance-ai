# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 15 · Does precomputing artist profiles help?
# MAGIC Run all once with Silver from notebook 02. This creates one Delta table if absent and logs a benchmark in MLflow. The agent in 14 stays unchanged. No Llama or AI Search calls.
# MAGIC
# MAGIC The first profile call took 5.913 s. The next four averaged 1.319 s. That difference alone cannot tell us whether startup, caching or other work caused the delay. Here we compare two ways of answering the same questions after warm-up.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Build one Gold row per artist
# MAGIC Silver stores one row per track. Gold computes totals and the top three genres ahead of time. Count tracks before expanding genres because a single song can have multiple tags. A left join preserves artists without genre tags.

# COMMAND ----------

from statistics import median
from time import perf_counter
import re
import mlflow
import pandas as pd

GOLD = "workspace.resonance.gold_artist_profiles"
GOLD_SELECT = """
WITH totals AS (
    SELECT artist_id, COUNT(*) AS track_count,
           COUNT_IF(array_contains(instruments, 'piano')) AS piano_tracks
    FROM workspace.resonance.silver_tracks
    GROUP BY artist_id
), tags AS (
    SELECT artist_id, explode(array_distinct(genres)) AS genre
    FROM workspace.resonance.silver_tracks
), counts AS (
    SELECT artist_id, genre, COUNT(*) AS tag_count
    FROM tags GROUP BY artist_id, genre
), ranked AS (
    SELECT artist_id, genre, tag_count,
           ROW_NUMBER() OVER (PARTITION BY artist_id ORDER BY tag_count DESC, genre) AS genre_rank
    FROM counts
), top_genres AS (
    SELECT artist_id, sort_array(collect_list(named_struct(
        'rank', genre_rank, 'genre', genre, 'tag_count', tag_count
    ))) AS genres
    FROM ranked WHERE genre_rank <= 3 GROUP BY artist_id
)
SELECT t.artist_id, t.track_count, t.piano_tracks, g.genres AS top_genres
FROM totals t LEFT JOIN top_genres g ON t.artist_id = g.artist_id
"""

build_s = None
if not spark.catalog.tableExists(GOLD):
    start = perf_counter()
    spark.sql(f"CREATE TABLE IF NOT EXISTS {GOLD} USING DELTA AS {GOLD_SELECT}")
    build_s = perf_counter() - start
    print(f"Gold build time: {build_s:.3f} s")
else:
    print("Reusing the existing Gold snapshot.")

stats = spark.sql(f"""
    SELECT COUNT(*), COUNT(DISTINCT artist_id), SUM(track_count), SUM(piano_tracks)
    FROM {GOLD}
""").first()
if tuple(stats) != (3565, 3565, 55609, 7750):
    raise ValueError(f"Unexpected Gold snapshot: {tuple(stats)}. Check Silver and Gold before timing.")
print("Verified 3,565 artists, 55,609 tracks and 7,750 piano tags.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Keep the same tool result
# MAGIC The Silver function uses the exact query from 14. Gold reads the precalculated values. Both return the same fields. We time the Python functions without individual MLflow tracing on either side.

# COMMAND ----------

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


def silver_profile(artist_id: str):
    if not isinstance(artist_id, str) or not re.fullmatch(r"artist_[0-9]{6}", artist_id):
        raise ValueError("Expected an artist ID like artist_466654.")
    rows = spark.sql(PROFILE_SQL, args={"artist_id": artist_id}).collect()
    return {
        "artist_id": artist_id,
        "tracks": rows[0].track_count,
        "piano_tracks": rows[0].piano_tracks,
        "top_genres": {r.genre: r.tag_count for r in rows if r.genre is not None},
    }


def gold_profile(artist_id: str):
    if not isinstance(artist_id, str) or not re.fullmatch(r"artist_[0-9]{6}", artist_id):
        raise ValueError("Expected an artist ID like artist_466654.")
    rows = spark.sql(f"""
        SELECT track_count, piano_tracks, top_genres
        FROM {GOLD} WHERE artist_id = :artist_id
    """, args={"artist_id": artist_id}).collect()
    if not rows:
        return {"artist_id": artist_id, "tracks": 0, "piano_tracks": 0, "top_genres": {}}
    row = rows[0]
    return {
        "artist_id": artist_id,
        "tracks": row.track_count,
        "piano_tracks": row.piano_tracks,
        "top_genres": {tag["genre"]: tag["tag_count"] for tag in (row.top_genres or [])},
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Compare six paired lookups
# MAGIC Warm both paths with a separate artist. Then alternate which runs first. Each measured ID appears once per path. We time through collect(), when Spark returns the data to Python. A mismatch stops the benchmark.

# COMMAND ----------

ARTISTS = ["artist_350347", "artist_441275", "artist_003471",
           "artist_000989", "artist_491348", "artist_423996"]
WARMUP = "artist_466654"


def benchmark(artists):
    if not artists or len(set(artists)) != len(artists) or WARMUP in artists:
        raise ValueError("Use distinct test artists and a separate warm-up artist.")
    if silver_profile(WARMUP) != gold_profile(WARMUP):
        raise ValueError("Profile mismatch during warm-up. Check the Gold snapshot.")
    results = []
    methods = [("silver", silver_profile), ("gold", gold_profile)]
    for index, artist in enumerate(artists):
        order = methods if index % 2 == 0 else methods[::-1]
        profiles, times = {}, {}
        for name, lookup in order:
            start = perf_counter()
            profiles[name] = lookup(artist)
            times[name + "_s"] = perf_counter() - start
        if profiles["silver"] != profiles["gold"] or profiles["silver"]["tracks"] == 0:
            raise ValueError(f"Missing artist or inconsistent profiles for {artist}: {profiles}")
        results.append({"artist_id": artist, "tracks": profiles["gold"]["tracks"],
                        "first": order[0][0], **times})
    return results


pairs = benchmark(ARTISTS)
display(pd.DataFrame(pairs).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Read the result and save it in MLflow
# MAGIC The median describes a typical lookup in this small sample. A ratio above 1 favors Gold. Inspect the individual pairs too. Setup time is separate. The test includes any caching provided by the environment and cannot establish cold-start performance.

# COMMAND ----------

def summarize(pairs):
    silver = median(r["silver_s"] for r in pairs)
    gold = median(r["gold_s"] for r in pairs)
    return {"silver_median_s": silver, "gold_median_s": gold,
            "silver_over_gold": silver / gold,
            "gold_faster_pairs": sum(r["gold_s"] < r["silver_s"] for r in pairs)}


metrics = summarize(pairs)
print(f"Matching profiles: {len(pairs)}/{len(ARTISTS)}")
print(f"Silver median: {metrics['silver_median_s']:.3f} s")
print(f"Gold median: {metrics['gold_median_s']:.3f} s")
print(f"Gold faster: {metrics['gold_faster_pairs']}/{len(pairs)} pairs")
print(f"Silver / Gold: {metrics['silver_over_gold']:.2f}x")

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/resonance-ai")
with mlflow.start_run(run_name="artist-profile-latency", nested=mlflow.active_run() is not None) as run:
    mlflow.log_params({"gold_table": GOLD, "warmup_artist": WARMUP, "pairs": len(pairs),
                       "built_gold": build_s is not None})
    mlflow.log_metrics(metrics)
    if build_s is not None:
        mlflow.log_metric("build_s", build_s)
    mlflow.log_dict({"pairs": pairs, "metrics": metrics}, "profile_benchmark.json")
    print("MLflow run:", run.info.run_id)

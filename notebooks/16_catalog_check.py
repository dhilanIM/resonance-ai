# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 16 · Check the catalog before a refresh
# MAGIC **First Lakeflow Jobs task** · Use `validate_catalog` as the upstream task. It reads the original file and the tables used for artist profiles. It spends no LLM tokens and writes no tables.
# MAGIC
# MAGIC A successful task means the file, Bronze, Silver and artist profiles agree for this teaching snapshot. An exception fails the task at the first inconsistent layer. This cannot tell us whether the source file itself is up to date.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Does Bronze match the file?
# MAGIC Compare both directions. A missing row, an extra duplicate or a changed tag can all affect the agent. The row count alone can miss a change to an existing track.
# MAGIC For the repair exercise, override `simulate_failure` with `true` for one manual run. It hides one track from the Bronze DataFrame for this check. Repair with `false` to read every track again.

# COMMAND ----------

from pyspark.sql import functions as F

SOURCE = "/Volumes/workspace/resonance/source_files/mtg_jamendo.tsv"
HEADER = "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS"


def check_layer(layer, expected, stored):
    # exceptAll compares by position and keeps duplicate rows, so align the columns.
    stored = stored.select(*expected.columns)
    missing = expected.exceptAll(stored).limit(1)
    extra = stored.exceptAll(expected).limit(1)
    if missing.unionByName(extra).take(1):
        raise ValueError(f"{layer} mismatch. Check for changed, missing or extra records.")
    print(f"PASS | {layer}")


source = (spark.read.text(SOURCE)
          .where(F.col("value") != HEADER)
          .select(F.col("value").alias("raw_line")))
bronze = spark.table("workspace.resonance.bronze_tracks")

dbutils.widgets.text("simulate_failure", "false")
if dbutils.widgets.get("simulate_failure").strip().lower() == "true":
    print("Simulation: hiding track_0790445 from the Bronze check only.")
    bronze = bronze.where(~F.col("raw_line").startswith("track_0790445\t"))

check_layer("Source to Bronze", source, bronze)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Does Silver preserve every track and tag?
# MAGIC Repeat the parsing rule from 02 in memory. Check every column, then verify the track IDs and the expected size of this dataset.

# COMMAND ----------

parts = bronze.select(F.split("raw_line", "\t").alias("fields"))
fields = F.col("fields")
tags = F.slice(fields, 6, F.size(fields) - 5)


def labels(prefix):
    matching = F.filter(tags, lambda tag: tag.startswith(prefix))
    return F.sort_array(F.transform(matching, lambda tag: F.regexp_replace(tag, "^" + prefix, "")))

expected_silver = parts.select(
    fields[0].alias("track_id"), fields[1].alias("artist_id"),
    fields[2].alias("album_id"), fields[3].alias("source_path"),
    fields[4].cast("double").alias("duration_s"),
    labels("genre---").alias("genres"),
    labels("instrument---").alias("instruments"),
    labels("mood/theme---").alias("moods"),
)

silver = spark.table("workspace.resonance.silver_tracks")
check_layer("Bronze to Silver", expected_silver, silver)
counts = silver.agg(F.count("*"), F.countDistinct("track_id"), F.countDistinct("artist_id")).first()
if tuple(counts) != (55609, 55609, 3565):
    raise ValueError(f"Unexpected Silver snapshot {tuple(counts)}. Check the source before changing the baseline.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Do all Gold artist profiles match Silver?
# MAGIC Recompute the expected profiles using the same ranking as 15. Here we check every artist, including those without genre tags. The search pilot and its index are outside this check.

# COMMAND ----------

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
expected_gold = spark.sql(GOLD_SELECT)
gold = spark.table("workspace.resonance.gold_artist_profiles")
check_layer("Silver to Gold artist profiles", expected_gold, gold)
print(f"Catalog check passed | {counts[0]:,} tracks | {counts[2]:,} artist profiles")

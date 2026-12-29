# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 02 · Load the music catalog
# MAGIC Run one cell at a time. Today's checkpoint is **Bronze**. The original 41-row table stays intact.
# MAGIC
# MAGIC Source: [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset#license), Bogdanov et al. (2019). Metadata for noncommercial study under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No audio is included.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Make a space for the original file
# MAGIC A Unity Catalog **volume** holds files. A Delta **table** holds rows that we can query.

# COMMAND ----------

spark.sql("CREATE VOLUME IF NOT EXISTS workspace.resonance.source_files")
print("Upload mtg_jamendo.tsv to /Volumes/workspace/resonance/source_files/")

# COMMAND ----------

# MAGIC %md
# MAGIC Use **File → Upload files to volume**. Choose the file named **mtg_jamendo.tsv** and the volume above. Wait for the upload to finish before continuing.
# MAGIC
# MAGIC ## 2 · Bronze · Keep each original record
# MAGIC Every tag occupies its own tab-separated field. Although the header has six fields, some records contain 39. Reading each line as text keeps all the tags.

# COMMAND ----------

from pyspark.sql import functions as F

source = "/Volumes/workspace/resonance/source_files/mtg_jamendo.tsv"
header = "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS"
raw = (
    spark.read.text(source)
    .where(F.col("value") != header)
    .select(F.col("value").alias("raw_line"))
)

def verify_bronze(frame):
    fields = F.split("raw_line", "\t")
    counts = frame.select(fields.alias("fields")).agg(
        F.count("*").alias("tracks"),
        F.countDistinct(F.col("fields")[0]).alias("unique_tracks"),
        F.countDistinct(F.col("fields")[1]).alias("artists"),
        F.sum(F.size("fields") - 5).alias("tags"),
    ).first()
    if tuple(counts) != (55609, 55609, 3565, 232882):
        raise ValueError(f"Unexpected catalog counts. Check the file and table before continuing. {counts}")
    return counts

verify_bronze(raw)
bronze_table = "workspace.resonance.bronze_tracks"
raw.write.format("delta").mode("ignore").saveAsTable(bronze_table)
print(verify_bronze(spark.table(bronze_table)))

# COMMAND ----------

# MAGIC %md
# MAGIC **Checkpoint** · Expect 55,609 unique tracks, 3,565 artists and 232,882 tags. Repeating this notebook keeps existing tables. These checks describe this dataset snapshot.
# MAGIC
# MAGIC ## 3 · Silver · Give the records a schema
# MAGIC Optional next session. Keep the first five fields, then collect all remaining fields as tags. An empty array means the catalog supplied no labels in that category.

# COMMAND ----------

from pyspark.sql import functions as F

parts = spark.table("workspace.resonance.bronze_tracks").select(
    F.split("raw_line", "\t").alias("fields")
)
fields = F.col("fields")
tags = F.slice(fields, 6, F.size(fields) - 5)

def labels(prefix):
    matching = F.filter(tags, lambda tag: tag.startswith(prefix))
    return F.sort_array(F.transform(matching, lambda tag: F.regexp_replace(tag, "^" + prefix, "")))

clean = parts.select(
    fields[0].alias("track_id"), fields[1].alias("artist_id"),
    fields[2].alias("album_id"), fields[3].alias("source_path"),
    fields[4].cast("double").alias("duration_s"),
    labels("genre---").alias("genres"),
    labels("instrument---").alias("instruments"),
    labels("mood/theme---").alias("moods"),
)
silver_table = "workspace.resonance.silver_tracks"
clean.write.format("delta").mode("ignore").saveAsTable(silver_table)
silver = spark.table(silver_table)
assert silver.count() == 55609
assert silver.where(F.size("moods") > 0).count() == 18486
display(silver.orderBy("track_id").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Gold · Rebuild the piano playlist candidates
# MAGIC Use the same expanded search rule as in lesson 01. Compare every field with our original 41 tracks. An empty difference in both directions means the two catalogs agree.

# COMMAND ----------

gold = spark.sql("""
    SELECT track_id, artist_id, duration_s, genres, instruments, moods
    FROM workspace.resonance.silver_tracks
    WHERE array_contains(instruments, 'piano')
      AND (array_contains(genres, 'alternativerock')
           OR (array_contains(genres, 'alternative') AND array_contains(genres, 'rock')))
""")
gold_table = "workspace.resonance.gold_piano_rock"
gold.write.format("delta").mode("ignore").saveAsTable(gold_table)
stored = spark.table(gold_table)
sample = spark.table("workspace.resonance.tracks").select(*stored.columns)
assert stored.count() == 41
assert stored.exceptAll(sample).isEmpty() and sample.exceptAll(stored).isEmpty()
print("All 41 tracks match the original playlist sample.")

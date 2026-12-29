# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 18 · What happens when a write runs twice?
# MAGIC Run all once on serverless compute. The lesson uses three [temporary Delta tables](https://docs.databricks.com/aws/en/tables/temporary-tables) and fictional tracks. It reads and writes no project tables. No LLM calls or earlier notebooks are needed.
# MAGIC
# MAGIC A **retry** repeats the same batch. A write is **idempotent** here if the second attempt leaves exactly the same rows and values as the first. We also need to keep tracks omitted from this partial update.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Meet the target and source
# MAGIC The **target** is the table we already have. The **source** is an incoming batch of changes. Track T01 stays untouched. T02 gets a corrected mood. T03 is new. The stable identifier is `track_id`.

# COMMAND ----------

import pandas as pd

initial = [("T01", "calm"), ("T02", "sad")]
incoming = [("T02", "melancholic"), ("T03", "energetic")]


def validate_ids(rows):
    ids = [key for key, _ in rows]
    if any(not key or not key.strip() for key in ids) or len(ids) != len(set(ids)):
        raise ValueError("Each batch needs one row per nonempty track_id.")


validate_ids(initial)
validate_ids(incoming)
for name, rows in [("r18_initial", initial), ("r18_changes", incoming)]:
    spark.createDataFrame(rows, "track_id STRING, mood STRING").createOrReplaceTempView(name)

display(pd.DataFrame(
    [(label, key, mood) for label, rows in [("Target", initial), ("Source", incoming)]
     for key, mood in rows], columns=["dataset", "track_id", "mood"]
))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Read the three write strategies
# MAGIC **APPEND** adds all incoming rows. **OVERWRITE** replaces the entire target in this example. **MERGE** compares IDs and chooses an action per row. Read the last statement from top to bottom.
# MAGIC
# MAGIC - `ON` identifies the same track in both tables.
# MAGIC - `WHEN MATCHED` updates T02 only if its mood changed. The operator `<>` means "different from". Both moods have a value in this example.
# MAGIC - `WHEN NOT MATCHED` inserts T03 on the first attempt. On retry, T03 already matches.
# MAGIC - T01 stays unchanged because the source has no row for it and we have no rule to delete it.

# COMMAND ----------

APPEND_SQL = """
INSERT INTO r18_append
SELECT track_id, mood FROM r18_changes
"""

OVERWRITE_SQL = """
INSERT OVERWRITE TABLE r18_overwrite
SELECT track_id, mood FROM r18_changes
"""

MERGE_SQL = """
MERGE INTO r18_merge AS target
USING r18_changes AS source
ON target.track_id = source.track_id
WHEN MATCHED AND target.mood <> source.mood THEN
    UPDATE SET mood = source.mood
WHEN NOT MATCHED THEN
    INSERT (track_id, mood) VALUES (source.track_id, source.mood)
"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Simulate a successful write followed by a retry
# MAGIC Each strategy starts with an independent copy of T01 and T02. The loop runs each SQL statement twice. The snapshots include duplicate rows, so even repeated identical records are visible.

# COMMAND ----------

def snapshot(table):
    rows = spark.sql(f"SELECT track_id, mood FROM {table} ORDER BY track_id, mood").collect()
    return [tuple(row) for row in rows]


def run_trial(strategy, statement):
    table = {"APPEND": "r18_append", "OVERWRITE": "r18_overwrite", "MERGE": "r18_merge"}[strategy]
    spark.sql(f"CREATE OR REPLACE TEMP TABLE {table} AS SELECT * FROM r18_initial")
    spark.sql(statement)
    first = snapshot(table)
    spark.sql(statement)
    retry = snapshot(table)
    return first, retry


trials = {
    "APPEND": run_trial("APPEND", APPEND_SQL),
    "OVERWRITE": run_trial("OVERWRITE", OVERWRITE_SQL),
    "MERGE": run_trial("MERGE", MERGE_SQL),
}
for strategy, (first, retry) in trials.items():
    print(strategy, "| First write:", first)
    print(strategy, "| Retry:", retry)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Check both requirements
# MAGIC **Same after retry** compares the full contents. **Correct catalog** checks that T01 survived, T02 changed, and T03 appears exactly once. A full overwrite can be right when the source contains the complete catalog. Here it only contains the changes.

# COMMAND ----------

expected = [("T01", "calm"), ("T02", "melancholic"), ("T03", "energetic")]
report = []
for strategy, (first, retry) in trials.items():
    report.append({
        "strategy": strategy,
        "initial_rows": len(initial),
        "first_write": len(first),
        "after_retry": len(retry),
        "same_after_retry": first == retry,
        "correct_catalog": retry == expected,
    })
display(pd.DataFrame(report))
if trials["MERGE"] != (expected, expected):
    raise ValueError("Inspect the two MERGE snapshots before continuing.")
print("MERGE verified | 1 unchanged track | 1 corrected track | 1 new track")

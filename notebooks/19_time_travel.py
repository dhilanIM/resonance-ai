# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 19 · Recover a deleted piano track
# MAGIC Run all once on Serverless. Section 3 creates a **new managed Delta table** with a unique name in `workspace.resonance`, uses three fictional tracks, then drops that practice table. Existing project tables stay untouched. No model calls.
# MAGIC
# MAGIC [Temporary tables](https://docs.databricks.com/aws/en/tables/temporary-tables) do not support time travel. This lab needs permission to create a table in the existing schema.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · How can a successful DELETE be a mistake?
# MAGIC Imagine we meant to keep T02, but our SQL removed it. That single statement runs as a **transaction**. A **commit** makes the change visible as a new version.
# MAGIC
# MAGIC | ACID property | What it means here |
# MAGIC | --- | --- |
# MAGIC | Atomicity | All changes in the statement take effect together or none do. |
# MAGIC | Consistency | The resulting table must satisfy its enforced rules. Our intention to keep T02 was never a rule. |
# MAGIC | Isolation | A reader sees a consistent snapshot, even while someone writes. |
# MAGIC | Durability | A committed change survives a session restart. |
# MAGIC
# MAGIC The **transaction log** tracks which files belong to each version. `DESCRIBE HISTORY` summarizes commits. Each **snapshot** is the table as it looked at a particular version.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Look back before restoring
# MAGIC **Time travel** reads a past version with `VERSION AS OF`. The current table stays as it is. **RESTORE** makes the earlier contents current again in a new commit. It affects the whole table, including any other edits since that version.
# MAGIC
# MAGIC We create an empty table and insert the three tracks in a separate commit. The insert gives us a populated version to revisit. We read version numbers from history, so the first data version may differ across runs.

# COMMAND ----------

from uuid import uuid4
import pandas as pd


def history(table):
    rows = spark.sql(f"DESCRIBE HISTORY {table}").collect()
    return [(int(row["version"]), row["operation"]) for row in rows]


def checked_commit(commits, start, expected_op):
    # History is newest first. Inspect every commit, even if OPTIMIZE is the latest.
    latest = commits[0][0]
    changes = [(v, op) for v, op in reversed(commits) if v > start]
    data_changes = [(v, op) for v, op in changes if op != "OPTIMIZE"]
    if ([v for v, _ in changes] != list(range(start + 1, latest + 1))
            or [op for _, op in data_changes] != [expected_op]):
        action = "Restore skipped." if expected_op == "DELETE" else "Recovery verification failed."
        raise ValueError(f"Expected one {expected_op} plus optional OPTIMIZE after v{start}. "
                         f"Found {changes!r}. {action}")
    return data_changes[0]


def tracks_at(table, version=None):
    past = "" if version is None else f" VERSION AS OF {version}"
    rows = spark.sql(f"SELECT track_id, mood FROM {table}{past} ORDER BY track_id").collect()
    return [tuple(row) for row in rows]


def check_rows(step, version, actual, expected, failure):
    print(f"{step} | v{version} | {actual!r}")
    if actual != expected:
        raise ValueError(
            f"{step} at v{version} | expected {expected!r} | got {actual!r}. {failure}"
        )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Delete T02, preview the old version, then recover
# MAGIC Compare **version_read** with **current_version**. In the preview row you can see T02 while it is still missing from the current table. Only the restore brings it back for everyone.
# MAGIC
# MAGIC [OPTIMIZE](https://docs.databricks.com/aws/en/tables/operations/optimize) can reorganize files and create a new version with the same rows. The lab checks every intervening operation and compares the actual IDs and moods before restoring.

# COMMAND ----------

def recovery_lab():
    table = f"workspace.resonance.lab19_{uuid4().hex}"
    expected = [("T01", "calm"), ("T02", "melancholic"), ("T03", "energetic")]
    kept = [("T01", "calm"), ("T03", "energetic")]
    print("Practice table:", table)
    spark.sql(f"CREATE TABLE {table} (track_id STRING, mood STRING) USING DELTA").collect()
    try:
        spark.sql(f"""
            INSERT INTO {table} VALUES
                ('T01', 'calm'), ('T02', 'melancholic'), ('T03', 'energetic')
        """).collect()
        before, insertion = history(table)[0]
        original = tracks_at(table)
        check_rows("Initial", before, original, expected, "Delete skipped.")
        check_rows("Saved version", before, tracks_at(table, before), original, "Delete skipped.")

        spark.sql(f"DELETE FROM {table} WHERE track_id = 'T02'").collect()
        after_delete = history(table)
        deleted, deletion = checked_commit(after_delete, before, "DELETE")
        remaining = tracks_at(table, deleted)
        check_rows("After delete", deleted, remaining, kept, "Restore skipped.")

        preview = tracks_at(table, before)
        check_rows("Time travel", before, preview, original, "Restore skipped.")
        live = tracks_at(table)
        commits = history(table)
        current = commits[0][0]
        check_rows("Current after preview", current, live, remaining, "Restore skipped.")
        checked_commit(commits, before, "DELETE")
        for version, operation in commits:
            if version > before and operation == "OPTIMIZE":
                print(f"v{version} | OPTIMIZE | Track IDs and moods verified.")

        spark.sql(f"RESTORE TABLE {table} TO VERSION AS OF {before}").collect()
        after_restore = history(table)
        restored, recovery = checked_commit(after_restore, current, "RESTORE")
        recovered = tracks_at(table, restored)
        check_rows("After restore", restored, recovered, original, "Recovery verification failed.")
        check_rows("Current after restore", after_restore[0][0], tracks_at(table), original,
                   "Recovery verification failed.")

        steps = [
            ("Initial", insertion, before, before, original),
            ("After delete", deletion, deleted, after_delete[0][0], remaining),
            ("Time travel", "SELECT (read only)", before, current, preview),
            ("After restore", recovery, restored, after_restore[0][0], recovered),
        ]
        return [
            {"step": step, "operation": op, "version_read": version,
             "current_version": latest, "tracks_read": ", ".join(key for key, _ in rows)}
            for step, op, version, latest, rows in steps
        ]
    except ValueError:
        print("History (version, operation):", history(table))
        raise
    finally:
        spark.sql(f"DROP TABLE {table}").collect()
        print("Practice table removed.")


report = recovery_lab()
display(pd.DataFrame(report))
print("Recovery verified | All three track IDs and moods match the original.")

# COMMAND ----------

# MAGIC %md
# MAGIC **Takeaway.** A valid transaction can still contain a human mistake. Preview the data before restoring it. [Time travel](https://docs.databricks.com/aws/en/tables/history) requires retained log entries and data files. Use separate backups for long-term recovery.

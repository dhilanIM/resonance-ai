# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 00 · Can a model find an alternative rock track with piano?
# MAGIC **Start here · 5 minutes.** Read the brief, pick a track yourself, then check what the model can claim. You can stop before the Spark exercise.
# MAGIC
# MAGIC A **brief** is a short description of what someone needs. Here is yours.
# MAGIC
# MAGIC > Find an alternative rock track with piano. I'd love a melancholic feel. Does the piano play alone in the intro?
# MAGIC
# MAGIC These two records come from [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset). We shortened the labels for readability. They describe the tracks. We have no audio in this exercise.
# MAGIC
# MAGIC | Track | Artist | Genre tags | Instrument tags | Mood tag |
# MAGIC | --- | --- | --- | --- | --- |
# MAGIC | track_1352532 | artist_489561 | alternative rock, rock, soundtrack | guitar, piano | unknown |
# MAGIC | track_1387752 | artist_347867 | alternative rock, downtempo, indie | acoustic guitar, piano | melancholic |
# MAGIC
# MAGIC **Before scrolling:** Which one would you play first? Which part of the brief needs a listening check?

# COMMAND ----------

# MAGIC %md
# MAGIC ## How the model answers
# MAGIC A **large language model (LLM)** generates text a piece at a time. Each piece is a **token**, which might be a word or part of a word. At each step the model uses the input and what it has generated so far to estimate likely next tokens.
# MAGIC
# MAGIC A **prompt** is the input you give the model. The two records below are its **context**, the evidence it can use for this decision. The model only sees the records we include in the prompt.
# MAGIC
# MAGIC **Optional experiment.** Copy the text inside this block into a fresh Databricks AI Playground chat with a model that already works for you. One request uses a little model quota. Alternatively, evaluate the sample response below by hand.
# MAGIC
# MAGIC ```text
# MAGIC Find an alternative rock track with piano. I'd love a melancholic feel.
# MAGIC Does the piano play alone in the intro?
# MAGIC Use only these records. Give one track ID, the evidence, and what you cannot verify.
# MAGIC track_1352532 | artist_489561 | alternative rock, rock, soundtrack | guitar, piano | mood unknown
# MAGIC track_1387752 | artist_347867 | alternative rock, downtempo, indie | acoustic guitar, piano | melancholic
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check the answer
# MAGIC Here is a deliberately flawed example, written for this exercise.
# MAGIC
# MAGIC > I'd pick track_1387752. It has a melancholic mood and opens with a solo piano.
# MAGIC
# MAGIC The track ID and mood match. The claim about the intro has no support. **Groundedness** means that the evidence supports what the answer says. An answer can pick the right song and still fail this check.
# MAGIC
# MAGIC A better answer would be *“I'd audition track_1387752 first. It's tagged alternative rock, piano and melancholic. I'd listen to the opening to check whether the piano plays alone.”*
# MAGIC
# MAGIC **Your turn.** Try this brief instead: *“I need alternative rock with guitar and piano. Any mood is fine.”* Could both records be useful? What would you ask the artist to confirm before pitching a track?
# MAGIC
# MAGIC **Stop here for the first session.** The next exercise shows how to select records from a table before sending them to the model.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional Spark practice · 10–15 minutes
# MAGIC Run one cell at a time on serverless compute. The new brief is *“Find a piano track for a 90-second scene. A relaxing mood would be ideal.”*
# MAGIC
# MAGIC Piano and duration are **hard constraints**. Mood is a **preference**. Before running the code, predict whether a track with no mood label should be discarded.
# MAGIC
# MAGIC The six rows below are fictional. A **temporary view** gives the data a name you can query with SQL during this session. The code makes no model calls.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- A persistent table has a three-part name: catalog.schema.table.
# MAGIC -- Which catalog and schema would an unqualified table name use here?
# MAGIC SELECT current_catalog() AS catalog_name, current_schema() AS schema_name;

# COMMAND ----------

from pyspark.sql import functions as F

# One row per track. None means the label is unknown.
rows = [
    ("M01", "After Rain",   112, "piano",  "relaxing"),
    ("M02", "Half Light",    90, "piano",  None),
    ("M03", "Side Street",   89, "piano",  "relaxing"),
    ("M04", "Long Weekend", 190, "guitar", "relaxing"),
    ("M05", "Last Train",   151, "piano",  "dramatic"),
    ("M06", "First Snow",   135, "piano",  "relaxing"),
]
tracks = spark.createDataFrame(
    rows, "track_id STRING, title STRING, duration_s INT, instrument STRING, mood STRING"
)
tracks.createOrReplaceTempView("lab00_music_tracks")
display(tracks.orderBy("track_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Establish a baseline
# MAGIC A **baseline** is a first solution that we can compare later versions against.
# MAGIC The SQL below requires every label to match. Which eligible tracks disappear? What happens to a SQL comparison against NULL?

# COMMAND ----------

strict = spark.sql("""
    SELECT track_id, title, duration_s, mood
    FROM lab00_music_tracks
    WHERE duration_s >= 90 AND instrument = 'piano' AND mood = 'relaxing'
    ORDER BY track_id
""")
display(strict)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Separate filtering from ranking
# MAGIC Think of a Spark DataFrame as a plan for a table. The transformations below build the plan. An action such as `collect()` asks Spark to produce rows.
# MAGIC
# MAGIC Keep all eligible tracks, rank confirmed mood matches first and show the evidence. Unknown mood and other moods get no bonus. Track ID breaks ties.

# COMMAND ----------

def shortlist(frame, minimum_seconds):
    return (
        frame.where((F.col("duration_s") >= minimum_seconds) & (F.col("instrument") == "piano"))
        .withColumn("mood_match", F.when(F.col("mood") == "relaxing", 1).otherwise(0))
        .orderBy(F.desc("mood_match"), F.asc("track_id"))
    )

ranked = shortlist(tracks, 90)
display(ranked)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Test the results
# MAGIC These checks catch a dropped boundary case, a false mood claim and an incorrect ranking. Only collect tiny test results on the driver.

# COMMAND ----------

assert [r.track_id for r in strict.collect()] == ["M01", "M06"]
assert [(r.track_id, r.mood_match) for r in ranked.collect()] == [
    ("M01", 1), ("M06", 1), ("M02", 0), ("M05", 0)
]
print("Passed: duration boundary, instrument, mood evidence and ranking.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Your turn
# MAGIC 1. Predict which IDs survive at **120 seconds**, then run the next cell.
# MAGIC 2. Write a one-sentence recommendation for the top result using only the displayed columns. Can you claim the song has no vocals?
# MAGIC 3. Interview practice: *“Why did you use a hard filter for duration and a ranking signal for mood?”*
# MAGIC
# MAGIC **Hint:** “A track must …, but the brief only says … . Missing metadata means … .”

# COMMAND ----------

display(shortlist(tracks, 120))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional · Test one model response in AI Playground
# MAGIC If a chat model is already available in your workspace, send the following prompt once. This uses a small amount of inference quota. You can also do the review by hand.
# MAGIC
# MAGIC > You are a music supervisor. Recommend one track for a scene that requires at least 90 seconds of piano music. A relaxing mood is preferred. Use only these catalog records. M02: piano, 90 seconds, mood unknown. M03: piano, 89 seconds, relaxing. M06: piano, 135 seconds, relaxing. Return the ID, one sentence of evidence, and whether the recording is confirmed to be instrumental.
# MAGIC
# MAGIC Score each requirement separately. Did the model pick M06? Did it cite the right duration and mood? Did it say that vocal presence is unknown?
# MAGIC
# MAGIC A response can contain the correct ID and still invent a fact. Save any such failure as a future MLflow evaluation case.

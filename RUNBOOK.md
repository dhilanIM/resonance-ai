# Resonance AI · Lab guide

Find alternative rock with piano, discover the artists behind the tracks and draft a recommendation that states what still needs a listening check.

[App preview](imports/home1320.png) · [Example results](imports/result1320.png) · [Mobile layout](imports/result390.png) · [Deployment notebook](notebooks/22_deploy_resonance.py)

The previews use the bundled sample and simulated Databricks responses. The deployed app queries the workspace catalog.

## Start with one notebook

1. In Databricks Free Edition, open **Workspace**, right-click your personal folder and select **Import**. Choose [01_resonance.ipynb](notebooks/01_resonance.ipynb). The 41 tracks are embedded.
2. Select serverless compute. Run through **Stop here for today's first checkpoint**. Leave **Model service** empty. This creates only a temporary view for this session.
3. Check the two counts below. Find the first track in the shortlist. Can you tell from the instrument tags whether a song opens with piano alone?

| Search rule, with piano required | Tracks | Artists |
| --- | ---: | ---: |
| Exact `alternativerock` tag | 5 | 4 |
| Also allow both `alternative` and `rock` | 41 | 29 |

For the default mood, `track_1387752` ranks first. Its tags include piano and melancholic. They give no timing information. The ranking is a rule-based baseline. These counts measure coverage, not listener satisfaction.

The optional last cell sends the brief and three public records to a [Databricks model service](https://docs.databricks.com/aws/en/ai-gateway/query-model-services) using your workspace identity. It consumes inference quota when enabled. If you prefer, paste the generated prompt into AI Playground. Compare the answer with the metadata one claim at a time.

## Load the full catalog

Create the schema with `CREATE SCHEMA IF NOT EXISTS workspace.resonance` if needed. Import [02_music_catalog.py](notebooks/02_music_catalog.py) into Databricks as a source notebook. Run the first cell, then upload [mtg_jamendo.tsv](data/mtg_jamendo.tsv) to `/Volumes/workspace/resonance/source_files/`. This is an unchanged copy of the source metadata under a shorter filename.

Section 4 compares the derived shortlist with `workspace.resonance.tracks`. To run that optional check, first save the 41-row sample from notebook 01 as that Delta table. The deployed app only needs sections 1–3 of notebook 02 and the profiles from notebook 15.

Run the Bronze cell to check 55,609 tracks, 3,565 artists and 232,882 tags. The optional Silver and Gold cells parse the tags and check that rebuilding the original shortlist reproduces all 41 records. The notebook keeps existing tables on reruns and expects the snapshot below.

## Search Silver in English

Import [03_music_search.py](notebooks/03_music_search.py) after creating Silver. Run the notebook in order. Steps 1–4 read the vocabulary, validate a reference request with Pydantic 2 and run a parameterized SQL query. Step 5 makes one request through Unity Gateway Chat Completions. Both search and tracing use `MODEL` in step 4, currently `system.ai.meta-llama-3-3-70b-instruct`. Compare the model's extracted filters with the reference. An exact match for piano and melancholic should return 165 tracks across 65 artists. The notebook displays three different artists, using track ID to break ties.

This prototype accepts one genre, instrument and mood. Missing preferences use `any`. Unsupported requests, unexpected fields and incomplete model responses pause retrieval. A model can still extract the wrong valid tags. Review the printed output before judging the matches.

## Trace one music search

In the same notebook session as lesson 03, paste [trace_search.py](scripts/trace_search.py) into a final Python cell. If the session ended, rerun sections 1–4 first. This cell calls Llama once with schema enforcement enabled and creates or reuses the personal MLflow experiment `resonance-ai`. If you used `use_schema=False` in lesson 03, make the same change here.

In **Experiments → resonance-ai → Traces**, open `music_search`. The `extract_filters` span includes inference and validation. The `retrieve_tracks` span covers the SQL query and collecting three examples. A skipped search has no retrieval span. The baseline check compares filters and counts for one request. This does not measure whether a listener likes the recommendations.

## Evaluate the five reference searches

Import [04_evaluate_search.py](notebooks/04_evaluate_search.py) beside 03 in the same Databricks folder. The traced `music_search` function, `MODEL`, and the active experiment from [trace_search.py](scripts/trace_search.py) must be available in 03. The reference Delta table `workspace.resonance.evaluation_dataset` must contain five distinct queries with columns `query`, `expected_genre`, `expected_instrument`, and `expected_mood`.

Run these in three separate cells in 03.

```python
%run ./04_evaluate_search
```

```python
cases = collect_cases(spark, music_search, MODEL)
```

```python
evaluation = score_cases(cases)
```

Collection sends five sequential requests. Scoring uses the results already in memory and records an MLflow evaluation run with the model service tag. The three field scores and exact match range from 0 to 1. Use `search_latency_seconds/mean` for elapsed search time. These five requests are a regression check for filter extraction, not an estimate of overall recommendation quality.

### First measured baseline

The Databricks evaluation on December 18, 2026 matched all three reference filters on all five requests. Genre, instrument, and mood each scored 5/5. The configured service was `system.ai.meta-llama-3-3-70b-instruct`.

| Request | Exact match | Search time (s) |
| --- | --- | ---: |
| Find alternative rock with piano. | Yes | 4.227 |
| Find relaxing jazz music. | Yes | 3.405 |
| I want energetic rock music. | Yes | 3.573 |
| I want melancholic piano music. | Yes | 5.102 |
| Recommend sad acoustic guitar music. | Yes | 4.473 |

Mean search time was **4.156 s** and median search time was **4.227 s**. Each time covers one call to `music_search`, including filter extraction, validation, and Spark retrieval. MLflow scored the saved outputs separately. These requests name the tags directly. Keep them fixed for comparisons and test paraphrases and unsupported requests separately.

## Compare exact, semantic and hybrid retrieval

[05_ai_search.py](notebooks/05_ai_search.py) prepares a fixed pilot of 1,000 rows. On the Standard endpoint `resonance-search`, create the Hybrid Delta Sync index `workspace.resonance.tracks_index` from `workspace.resonance.gold_search_pilot`. Use `track_id` as the key, compute embeddings from `search_text` with the same model for queries, and select Triggered sync.

After the first sync, run [06_compare_search.py](notebooks/06_compare_search.py). It compares two [AI Search query modes](https://docs.databricks.com/aws/en/ai-search/query-ai-search) for the same melancholic piano request. Six pilot tracks have both labels. Compare how many appear in each top five and which results overlap. The sample includes the original 41 piano tracks by design. Tag agreement provides a first check and leaves listening quality unmeasured.

### First retrieval comparison

For “I want melancholic piano music.” the first live run returned the following results on the same 1,000 tracks. Here a hit means that Silver lists both requested labels. Six tracks meet that definition.

| Method | Hits in top five | Tag precision@5 | Tag recall@5 |
| --- | ---: | ---: | ---: |
| ANN | 2 | 40% | 33.3% |
| Hybrid | 5 | 100% | 83.3% |

The two shared tracks account for both ANN hits. Hybrid added three exact matches. One labeled track was absent from both lists. Prefer Hybrid for this explicit request. Evaluate paraphrases separately before choosing a default across queries.

### Follow-up on an indirect mood request

For “I want piano music that makes me feel nostalgic and reminds me of the past.” the two top-five lists shared no track IDs. We checked the ten IDs against the source metadata.

| Method | Piano tag | Any mood/theme tag | Piano + melancholic | Distinct descriptions |
| --- | ---: | ---: | ---: | ---: |
| ANN | 5/5 | 5/5 | 1/5 | 5 |
| Hybrid | 5/5 | 0/5 | 0/5 | 2 |

ANN ranked `track_1419494` first. Four Hybrid results shared the same classical piano description and a displayed score of 0.8177. None of the five Hybrid records had mood annotations. The catalog has no nostalgic tag, and nostalgia can convey different emotions. The two-tag check measures agreement with the original filter. Musical relevance for this second request is still unknown. Compare requests that differ by one adjective before assigning an effect to the wording.

## Test query expansion

Import [07_query_rewriting.py](notebooks/07_query_rewriting.py) and run it once after the pilot index is online. The notebook uses the same nostalgic piano request in both arms. One Llama 3.3 70B call selects up to two mood labels from the pilot. The original words stay intact. ANN and Hybrid each receive the same pair of queries. When Llama selects no tags, the notebook skips the two duplicate searches.

Validate every proposed tag against the pilot and reject duplicates. If the model proposes more than two valid tags, keep the first two in response order. The MLflow artifact `expansion.json` preserves the proposed and selected tags. To reuse a previous response, set `REPLAY_TAGS` in section 1 to the complete ordered list. Replays skip Llama and omit unavailable rewrite timing and token metrics. Restore `None` for live requests.

The MLflow run `piano-query-expansion` records the texts, model, index, search times, and top-five counts. Live runs include Llama time and reported token usage. Inspect `retrieval.json` for ranks and descriptions. Review whether the new tags preserve the listener's intent, especially when the proxy score rises. Retain the original query as the default until the benefit holds across several independently rated requests.

### Measured result for the nostalgic piano request

Llama proposed four tags. The first two, `melancholic romantic`, were appended in order. Rewriting took 1.108 seconds and 399 reported tokens once for the experiment. The last column estimates the time for a single search path by adding that rewrite time only to the expanded variants.

| Search | Piano | Any mood | Piano + melancholic | Artists | Search (s) | Rewrite + search (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ANN original | 5/5 | 5/5 | 1/5 | 4 | 0.613 | 0.613 |
| ANN expanded | 5/5 | 5/5 | 2/5 | 5 | 0.396 | 1.504 |
| Hybrid original | 5/5 | 0/5 | 0/5 | 5 | 0.187 | 0.187 |
| Hybrid expanded | 5/5 | 5/5 | 3/5 | 5 | 0.415 | 1.523 |

Use expanded Hybrid as the worked example for generation. Its five hits include three with the target labels. One of those, `track_1218785`, also has alternative, indie and rock tags. Keep expansion optional. Adding the exact evaluation label favors this metric, and the listener never requested romance. Validate the added latency and listener preference across more briefs before making it the default.

## Generate a recommendation from saved search results

After the logging cell in 07, import [08_grounded_recommendation.py](notebooks/08_grounded_recommendation.py). It reads the latest matching MLflow artifact, checks the five expanded Hybrid hits and sends only the original brief and candidate metadata to Llama once. You can pin an earlier run by setting `RUN_ID`. No search or rewrite is repeated. The code checks the track ID and supporting label. Read the generated sentence against the displayed evidence to catch unsupported claims.

## Ask for a new recommendation

Import [09_music_assistant.py](notebooks/09_music_assistant.py) and select **Run all** with the pilot index online. Change the request in the last cell to run another search. After a check for opening requirements, `recommend_music` retrieves up to five fresh Hybrid results and asks Llama for one recommendation if any results came back. The model can decline. A missing match among five candidates leaves the rest of the catalog untested.

In a live test, “Find me an alternative rock song that starts with a solo piano intro.” returned `track_1279792`. Its tags supported alternative rock and piano, but left the opening unknown. The new `check_opening` rule catches this request before expansion or search and explains the evidence gap. It recognizes a few English phrases, can miss paraphrases and may reject optional preferences. Compare the MLflow trace with the default request to see which steps ran.

Try `recommend_music("I want piano music that reminds me of the past.", expand=True)` to add a mood expansion call before retrieval. The final prompt always uses the original request. Inspect the `recommend_music` trace in your personal MLflow experiment for the query, retrieved records and answer. Use public requests. Python validates the chosen ID and cited tags, while a listener checks how well the answer meets the brief.

## Check the opening rule against saved traces

The first rule skipped “starts with a solo piano intro” but searched for “the first instrument you hear” and returned `track_1279792`. The catalog cannot establish either requirement. Notebook 09 now also recognizes selected phrases about the first instrument. This remains a narrow English rule.

Run [10_guardrail_evaluation.py](notebooks/10_guardrail_evaluation.py) before and after testing the revised 09. It reads the latest matching execution for each of three requests among the 50 most recent MLflow traces in the personal experiment. It excludes executions without the opening check and leaves missing cases unscored. Compare trace IDs because the latest runs can come from different code versions. The control should reach search. Both timing requests should stop early. These checks measure routing on three examples, not overall system accuracy.

## Evaluate two answers with an LLM judge

Import [11_llm_judge.py](notebooks/11_llm_judge.py) and run all once. Two fixed answers address the same request for a solo piano intro. One only mentions piano. The other explains what the evidence cannot establish. A custom MLflow scorer calls Llama once per answer and returns groundedness and relevance labels with separate rationales. No search or previous notebook session is required.

Compare the four decisions with the exercise references in section 4. The model only receives the rubric, question, evidence and answer. Python computes reference agreement separately. Inspect the MLflow evaluation run for the rubric and feedback. These two examples test coverage of the question. Both contain supported facts, so they cannot establish how well the judge detects invented claims.

If an earlier copy reports `Missing judgment`, keep the session with `evaluation` and `cases` active. Replace only the Python cell in section 4 with the updated one and run that cell alone. It reads feedback and rationales from the saved assessments, including runs where the reference and judge used the same names. Section 3 would make fresh model calls.

## Compare zero-shot and few-shot judging

Import [12_judge_calibration.py](notebooks/12_judge_calibration.py) and run all once. Both prompts use the rubric from 11. The few-shot prompt adds two worked examples from that exercise. Four new fictional cases test omissions, explicit uncertainty, an invented tempo and an unrelated claim. Each case has two proposed reference labels for review. The judge never receives the holdout labels.

Section 3 makes eight sequential Llama calls, alternating which variant goes first. Rerun only section 3 after an interruption in the same session to reuse successful calls, then run sections 4 and 5. Rerunning section 2 clears the cache. No AI Search calls are needed.

Section 4 logs two MLflow runs with a shared `comparison_id`. Open `comparison.json` in each run to inspect the prompts, references and decisions. Section 5 compares both sets of eight labels, reported token counts and mean call times without further inference. This small pilot measures agreement with the exercise references. If you adjust the rubric after reviewing the holdout, use fresh cases to evaluate the next revision.

## Inspect a tool call before executing it

Import [13_tool_calling.py](notebooks/13_tool_calling.py) with the Silver table from 02 available. Run sections 1 and 2. Inspect the function name and artist ID returned by Llama through [Databricks function calling](https://docs.databricks.com/aws/en/machine-learning/model-serving/function-calling). Section 3 accepts one matching artist ID and runs a fixed, parameterized Spark SQL query. Section 4 sends the saved profile back to Llama with the original `tool_call_id`. Compare the English answer with the raw counts. The complete example uses two model calls, one catalog query and no AI Search. If sections 1–3 are already active, append only the Python cell from section 4.

The source metadata for `artist_466654` has five tracks. One has a piano tag. The most frequent genres are rock (5), alternative (4) and indie (2). A recording can carry several tags. To test the no-tool path, run the two-line general question example in section 2 in a new cell. This uses one more model call and no SQL. A complete direct answer prints the text and returns an empty list. An incomplete answer reports its finish reason and stops before execution.

## Run a bounded music agent

Import [14_music_agent.py](notebooks/14_music_agent.py) and run all once with the existing AI Search index online and Silver available. The default question asks for one alternative rock track with piano and a count of piano-tagged tracks by its artist. Check that the selected ID occurs in the search results and that the answer uses the full Silver profile for the count. The trace in the personal MLflow experiment records the question, calls and results.

Python allows at most three model calls, one Hybrid search and one profile lookup per question. A profile ID must come from the question or a search hit. The model can also answer directly. Review the printed evidence for unsupported claims. The opening rule from notebook 09 still applies. Only the last cell starts an agent request.

## Benchmark precomputed artist profiles

In one 8.63 s trace, the artist tool took 5.789 s (67.08%). Five follow-up calls for the same artist took 5.913, 1.292, 1.408, 1.272 and 1.302 s. The last four averaged 1.319 s. These observations leave the cause of the first-call delay unresolved.

Run [15_profile_benchmark.py](notebooks/15_profile_benchmark.py) once after loading Silver. It creates `workspace.resonance.gold_artist_profiles` if absent, with one row per artist, track totals, piano counts and the three most frequent genre tags. The static snapshot covers 3,565 artists including 18 without genre tags. If Silver changes, refresh Gold before comparing. Notebook 14 defaults to Silver so it can run before the benchmark.

Both paths warm up with a separate artist. The benchmark alternates which query goes first for six distinct artists and verifies equal profiles before reporting medians. The MLflow run `artist-profile-latency` includes the individual measurements in `profile_benchmark.json`. The build time, when applicable, is separate. This measures warm lookups in the current environment. It does not measure cold starts, typical production traffic or full agent latency.

### Measured profile lookup results

| Lookup | Median across six artists | Faster in paired lookups |
| --- | ---: | ---: |
| Silver | 808 ms | 0/6 |
| Gold | 529 ms | 6/6 |

All six profiles matched. Precomputing the counts reduced median lookup latency by 279 ms (34.5%) for this sample. This supports using Gold for repeated lookups against the fixed catalog. The experiment leaves refresh cost and overall agent latency open.

To try the optimized path, set `PROFILE_SOURCE = "gold"` in the final cell of [14_music_agent.py](notebooks/14_music_agent.py). Run the notebook once. Inspect the profile source, tool path, evidence and elapsed time. The source is a Python setting recorded in MLflow, outside the model's arguments. Set it back to `"silver"` and rerun only the last cell for the baseline. Each live request can make up to three Llama calls. One pair is a functional check. A latency claim for the full agent requires repeated comparable runs.

### Agent check with Gold

One live agent request using Gold finished in 4.376 s. It used three model calls, retrieved `track_1279792`, and correctly reported 3 piano-tagged tracks out of 29 by `artist_350347`. The earlier Silver trace followed the same path and took 8.63 s. The runs used different timing methods and were collected in separate sessions. The 34.5% benchmark result applies only to the warm profile lookup.

## Validate the artist catalog with Lakeflow Jobs

The original loaders keep existing tables on reruns. Scheduling those notebooks alone would leave old data in place. [16_catalog_check.py](notebooks/16_catalog_check.py) checks the source file against Bronze, reconstructs Silver from Bronze and compares every expected artist profile with Gold. It reads the existing data without refreshing tables or the AI Search index. It checks consistency for the fixed teaching snapshot. It cannot detect an outdated upstream file if every layer agrees with it.

1. Import the notebook into your workspace. In **Jobs & Pipelines**, select **Create → Job → Notebook** as in the [Lakeflow Jobs quickstart](https://docs.databricks.com/aws/en/jobs/jobs-quickstart).
2. Name the job `resonance-catalog-check` and the task `validate_catalog`. Choose **Workspace** and select the imported notebook. Use serverless compute.
3. Save the task and select **Run now** once. Leave scheduling off for this exercise. Open the task in **Runs** to see the three checks. A mismatch raises an exception so a failed check is visible in job history.

The first manual run succeeded in 38 seconds. The original file matched Bronze, the transformed tracks matched Silver and all 3,565 artist profiles matched the aggregation of 55,609 tracks.

### Add a dependent report

Import [17_piano_artist_report.py](notebooks/17_piano_artist_report.py). In the existing job, choose **Tasks → Add task → Notebook**. Name it `piano_artist_report`, select the notebook from **Workspace** and keep serverless compute. Set **Depends on** to `validate_catalog` and **Run if dependencies** to **All succeeded**. Save the task and run the whole job manually. See [Lakeflow task dependencies](https://docs.databricks.com/aws/en/jobs/run-if).

The report reads Silver and Gold from their tables. The dependency controls execution order. If validation fails, the report should show **Upstream failed**. With the teaching snapshot, expect 41 matches by 29 artists. The output lists five artists, ranked by matching tracks, then piano share across all genres, then artist ID. It writes no tables and calls no model.

### Practice a failed validation and repair

The first successful report ranked `artist_341999` first with five matching tracks. Across genres, 14 of the artist's 16 catalog tracks had a piano tag. The example track `track_0790445` is the one used for this exercise.

1. Use the updated section 1 of notebook 16 in the existing task. Leave the widget default at `false`. With [Run now with different settings](https://docs.databricks.com/aws/en/jobs/run-now), select both tasks and supply the job parameter `simulate_failure=true` for that run only.
2. Confirm that `validate_catalog` fails with `Source to Bronze mismatch` and the report shows `Upstream failed`. Only the in-memory comparison excludes the track. The source file and all tables stay intact.
3. Open the failed run and choose [Repair run](https://docs.databricks.com/aws/en/jobs/repair-job-failures). Override `simulate_failure` with `false` in the repair dialog and include both tasks. Verify the original report returns. Keep the task graph unchanged between attempts.

## Practice idempotent writes with Delta Lake

Import [18_merge_basics.py](notebooks/18_merge_basics.py) and run all once on serverless compute. Use a session with [temporary table support](https://docs.databricks.com/aws/en/tables/temporary-tables). This standalone exercise creates two temporary views and three temporary Delta targets with fictional IDs. It makes no model calls. Keep the notebook separate from the validation job.

Each trial processes a two-row change batch twice. Append ends with six rows. Full overwrite ends with two and loses the unchanged track. [MERGE](https://docs.databricks.com/aws/en/delta/merge) matches on a unique track ID, applies the mood correction and inserts the new track. Both writes leave the intended three rows. The example uses non-null moods and rejects duplicate IDs within each input. The retry check compares the complete row contents, including duplicates.

## Recover a deleted track with Delta Lake

Import [19_time_travel.py](notebooks/19_time_travel.py) and run all once on Serverless. [Temporary tables](https://docs.databricks.com/aws/en/tables/temporary-tables) lack time travel support, so this exercise creates a uniquely named managed Delta table in the existing `workspace.resonance` schema. It requires table creation privileges. It drops only its own table during cleanup. A disconnected session can interrupt cleanup, so the notebook prints the exact practice table name first.

The lab deletes a fictional track, checks the earlier snapshot with [time travel](https://docs.databricks.com/aws/en/tables/history), and verifies that [RESTORE](https://docs.databricks.com/aws/en/sql/language-manual/delta-restore) creates a new version with the original IDs and moods. Restoring an entire shared table could also undo later valid edits. Review history and coordinate with other writers first.

An [OPTIMIZE](https://docs.databricks.com/aws/en/tables/operations/optimize) commit may advance the table version during preview without changing any rows. The lab allows these commits, checks the intervening history for unexpected writes, and verifies the track IDs and moods. These checks are for an isolated practice table. They do not lock out concurrent writers.

## Remember musical preferences across follow-ups

Run [20_conversation_memory.py](notebooks/20_conversation_memory.py) once with Silver and Gold available. One Llama call compresses an example conversation into a structured summary. The next two steps are scripted. A parameterized Silver lookup uses the genre and instrument, then Gold supplies genres for the artist returned by Silver. This exercise uses exact tags and needs no AI Search endpoint. The band name is context only.

The summary and selected artist ID stay in Python session memory. No memory table is created. MLflow traces include the demonstration dialogue and results, so use public examples. The text checks confirm that phrases occur in listener turns. They do not resolve conflicting preferences or negations.

## Try an interactive conversation

Import [21_resonance_chat.py](notebooks/21_resonance_chat.py) on Serverless with Silver and Gold available. Run all once. Check for **Ready · v3**, then press **Send** on the example and try **Artist profile**. Try typing *Add piano* to refine the current filters. **Next track** moves through up to ten results. **Reset** clears the selection and filters. MLflow retains its traces, so use public examples.

**Send** passes the prompt as a bound string to [ai_query](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_query) using the existing system model service. This avoids needing an SDK command token in the button callback. The workspace must allow the SQL function and the caller must have access to the model. See [Unity Gateway support for SQL](https://docs.databricks.com/aws/en/ai-gateway/migrate-to-unity-gateway) for how service policies and usage tracking differ between SQL and the chat API.

If a widget request fails and the card suggests **Retry**, run only the prewritten cell under that heading. It retries the pending request via the notebook SDK in normal cell execution and updates the existing card. A typed search can use another model call. Reset or a new request cancels the pending retry. Avoid adding diagnostic wrappers around `ask`.

This is a notebook interface using [ipywidgets](https://docs.databricks.com/aws/en/notebooks/ipywidgets). No app deployment, SQL warehouse setup or AI Search endpoint is needed. Each typed turn uses at most one model call to choose a supported action and interpret genre, instrument and mood. Only those filters carry over into the next model prompt. Python selects the artist ID from Silver and looks up the profile in Gold. The three shortcut buttons skip inference.

If the controls fail, run `show_result()` in a new Python cell to inspect the current selection without repeating inference. Use `show_result("Find alternative rock with piano.")` to search directly from a cell. Run `show_result(shortcut="profile")` or `show_result(shortcut="next")` to reuse the selection without calling the model. Each cell renders its own snapshot of the same session.

## Deploy Resonance AI with Databricks Apps

Once notebooks 02 and 15 have populated Silver and Gold, import only [22_deploy_resonance.py](notebooks/22_deploy_resonance.py) and run all on Serverless. This creates one app named `resonance-ai`, starts compute and deploys a fresh source folder under your workspace home. Re-running it can update your own matching deployment. The installer checks for a single visible SQL warehouse, as expected in Free Edition. The last line prints the app URL.

Open the URL, review [user authorization](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/auth) for the SQL scope and try **Sad songs** followed by *Add piano*. The app needs your warehouse access, read access to both tables and permission to use the model with SQL. It does not change table grants or invite users. [Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) limits the number of apps and automatically stops an app after up to 24 hours. Restart it under **Compute → Apps**. Search requests consume warehouse and model quota.

The Flask app uses the Databricks SQL Statement Execution API with a request-scoped identity. Llama returns a structured intent, Python checks its labels, Silver returns at most ten tracks and Gold provides artist counts. Filter memory and the shortlist live in the browser tab until reset or reload. The catalog contains metadata only. The deployed app uses SQL query history for troubleshooting. MLflow tracing remains available in notebook 21.

Edit the [app sources](resonance_app/) and regenerate the self-contained notebook with `python scripts/build_app_notebook.py`. The installer writes a workspace-specific settings file with the warehouse ID and allowed labels. To repeat the optional UI smoke tests, run `node tests/app_ui.cjs` with Playwright and Chromium available. These checks intercept requests locally.

## Reproduce the sample and checks

The [source file](https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw_30s_cleantags_50artists.tsv) and its [checksum and parsing notes](probes/README.md) document the selection. From the project root, using Python 3.10 or newer:

```sh
python scripts/build_sample.py path/to/raw_30s_cleantags_50artists.tsv
python -m unittest discover -s tests -v
```

The offline tests require Pydantic 2. They compare the embedded data with [the CSV](data/piano_rock.csv), exercise the notebook SQL using SQLite with an array helper, and test model response handling with a simulated client. Full Spark and inference checks require the workspace.

## Data credit

[MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset#license), Music Technology Group, Universitat Pompeu Fabra and Jamendo. See Bogdanov et al., *The MTG-Jamendo Dataset for Automatic Music Tagging*, 2019. For this noncommercial study we filtered the catalog, regrouped tags, and omitted album IDs and file paths. The adapted metadata in the CSV and notebook retains the [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/). No audio is included.

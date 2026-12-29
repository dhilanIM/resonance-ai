# Resonance AI

**Conversational music discovery on Databricks.** Ask for sad songs, then say “Add piano.” Resonance keeps the mood, searches 55,609 tracks and shows the tags behind each match. Select an artist to see how often they use piano across their catalog.

[App source](resonance_app/) · [Deployment notebook](notebooks/22_deploy_resonance.py) · [Full lab guide](RUNBOOK.md) · [Tests](tests/)

![Deployed Resonance AI app showing the seventh sad piano track, its tags and the shortlist](imports/sad-piano-live.png)

*Captured in the deployed Databricks App. The cover is an original illustration. The app searches metadata and does not stream recordings.*

## What happens when you add piano?

| Request | Active filters | Matching tracks | Artists |
| --- | --- | ---: | ---: |
| “I love sad songs. Recommend some.” | `sad` | 749 | 223 |
| “Add piano to my preferences.” | `sad`, `piano` | 310 | 109 |

The table shows counts computed from the [source metadata](data/mtg_jamendo.tsv). The app returns up to ten results. In the screenshot, result seven is `track_0259324` by `artist_003786`. The [search replay](tests/test_music_search.py) checks the visible IDs, their order and both filters using recorded filter values. The [profile test](tests/test_profile_benchmark.py) verifies that 41 of this artist's 68 tracks carry the piano tag.

## Architecture

```mermaid
flowchart LR
    Raw[MTG-Jamendo TSV] --> Bronze[Bronze · raw lines]
    Bronze -->|PySpark| Silver[Silver · track tags]
    Silver -->|Spark SQL| Gold[Gold · artist profiles]
    Browser[Browser · active filters] --> App[Databricks Apps · Flask]
    App -->|SQL statement API| Model[ai_query · Llama 3.3 70B]
    Model -->|Structured intent| Check[Python validation]
    Check -->|Parameterized search| Silver
    App -->|Artist ID| Gold
```

- **Data quality.** A record can have up to 39 tab-separated fields despite the six-column header. The loader keeps all tag fields. A [Lakeflow Job](notebooks/16_catalog_check.py) validates each layer before a [dependent artist report](notebooks/17_piano_artist_report.py) runs.
- **Conversation.** The browser retains the current filters and shortlist until reset or reload. Python validates model output against catalog tags, then runs fixed SQL. The model never writes SQL. The artist button uses the selected ID, and moving through the shortlist requires no model call.
- **Evidence.** A piano tag confirms the catalog annotation. It cannot tell us whether the song opens with a piano solo. The app declines common questions about instrument timing. Results use deterministic ordering within a match tier. They do not estimate listener satisfaction.

## Engineering results

| Experiment | Observed result | Scope |
| --- | --- | --- |
| [Precomputed artist profiles](notebooks/15_profile_benchmark.py) | Median lookup fell from 808 ms to 529 ms, a **34.5% reduction**. All six pairs returned matching profiles. | Six warm paired lookups with alternating query order. Excludes table builds and full application latency. |
| [Search strategy](notebooks/06_compare_search.py) | For “melancholic piano,” hybrid search matched both tags on 5/5 results and ANN on 2/5. For a nostalgia paraphrase, hybrid matched 0/5 and ANN 1/5. | Two requests on a 1,000-track pilot. Tag overlap is a proxy for relevance. |
| [Judge calibration](notebooks/12_judge_calibration.py) | Both zero-shot and few-shot judges agreed with 7 of 8 reference labels. | Four held-out examples, two criteria each. Too few to establish a general winner. |

The deployed app uses SQL tag filtering and SQL query history. The [tool-calling agent](notebooks/14_music_agent.py), AI Search, RAG and MLflow evaluation are separate notebook experiments. The [lab guide](RUNBOOK.md) covers their configuration and results.

## Run on Databricks

Use a workspace with Serverless, a single visible SQL warehouse, access to `system.ai.meta-llama-3-3-70b-instruct` and permission to create an app. The app uses the viewer's SQL authorization.

1. Create the schema once with `CREATE SCHEMA IF NOT EXISTS workspace.resonance`. Run sections 1–3 of [02](notebooks/02_music_catalog.py), uploading [mtg_jamendo.tsv](data/mtg_jamendo.tsv) when prompted. Section 4 is a separate comparison with the 41-track sample.
2. Run [15](notebooks/15_profile_benchmark.py) to build Gold. Run [16](notebooks/16_catalog_check.py) with its default parameters to check all three layers.
3. Import [22](notebooks/22_deploy_resonance.py) and choose **Run all** to create or update the project app. Open the printed URL and review the requested SQL permission. Queries consume warehouse and model quota.
4. Choose **Sad songs**, type *Add piano*, then try **Artist profile**. Select **Next track** to change the selection. The previous artist's details should clear.

## Verify locally

Use Python 3.10 or later with Pydantic 2. From the repository root run

```sh
python -m unittest discover -s tests
```

The suite uses the real metadata, SQLite adapters and simulated Databricks responses. It runs without cloud credentials. See [the runbook](RUNBOOK.md) for optional browser checks and app packaging.

## Data and attribution

[MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset), Bogdanov et al. (2019), Music Technology Group at Universitat Pompeu Fabra and Jamendo. The TSV is a renamed copy of the original metadata. The learning sample and app views filter tracks and regroup tags. Metadata and its adaptations retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for noncommercial use. [Source and checksum](probes/README.md). No audio files are included.

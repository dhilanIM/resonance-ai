"""Package readable app sources into one importable Databricks notebook."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("app.py", "catalog.py", "index.html", "app.yaml", "requirements.txt", "gunicorn.conf.py")

INTRO = '''# Databricks notebook source
# MAGIC %md
# MAGIC # Resonance AI · 22 · Deploy the music discovery app
# MAGIC **Run all once on Serverless** to create and start one Databricks App named `resonance-ai`. This uses your workspace's Apps quota. Searching uses your SQL warehouse and model quota. This notebook does not issue a model request.
# MAGIC
# MAGIC Your workspace account needs access to the existing Silver and Gold tables and one SQL warehouse. App users authorize the `sql` scope in Databricks. This script does not grant access to other users or write music tables.

# COMMAND ----------

import json
from uuid import uuid4
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.apps import App, AppDeployment
from databricks.sdk.service.workspace import ImportFormat

w = WorkspaceClient()
APP_NAME = "resonance-ai"
DESCRIPTION = "Resonance AI | MTG-Jamendo music discovery | lesson 22"
owner = w.current_user.me().user_name
warehouses = [item for item in w.warehouses.list()
              if item.id and getattr(item.state, "value", "") not in ("DELETED", "DELETING")]
if len(warehouses) != 1:
    raise ValueError(f"Expected one visible Free Edition SQL warehouse. Found {len(warehouses)}. No app created.")
print("SQL warehouse:", warehouses[0].name)
spark.sql("SELECT artist_id, track_count, piano_tracks, top_genres FROM workspace.resonance.gold_artist_profiles LIMIT 1").collect()
vocab = {}
for key, column in [("genre", "genres"), ("instrument", "instruments"), ("mood", "moods")]:
    rows = spark.sql(f"SELECT explode({column}) AS tag FROM workspace.resonance.silver_tracks").distinct().collect()
    vocab[key] = sorted(row.tag for row in rows if row.tag)
    if not vocab[key]:
        raise ValueError(f"No {key} tags found. Verify Silver before deploying.")
print("Catalog ready | Silver and Gold")

# COMMAND ----------

# MAGIC %md
# MAGIC ## App source
# MAGIC The six files below are bundled for a single import. The setup adds the warehouse ID and allowed catalog labels. No token is stored.

# COMMAND ----------

files = {}
'''

DEPLOY = '''
# COMMAND ----------

# MAGIC %md
# MAGIC ## Deploy and open
# MAGIC A new source folder keeps previous files intact. An existing app is reused only if it belongs to this exercise and the current user. Open the final URL and review the SQL permission. Try **Sad songs**, then type *Add piano*.

# COMMAND ----------

def deploy():
    try:
        app = w.apps.get(APP_NAME)
    except NotFound:
        app = None
    if app is not None:
        if app.description != DESCRIPTION or app.creator != owner or "sql" not in (app.user_api_scopes or []):
            raise ValueError("The name resonance-ai is in use by another app or the SQL scope is missing. Deployment paused.")
        if app.pending_deployment:
            raise ValueError("A deployment is already in progress. Check Compute > Apps.")

    folder = f"/Users/{owner}/resonance_app/{uuid4().hex[:12]}"
    w.workspace.mkdirs(folder)
    files["settings.json"] = json.dumps({"warehouse": warehouses[0].id, "vocabulary": vocab})
    for name, content in files.items():
        w.workspace.upload(f"{folder}/{name}", content.encode("utf-8"), format=ImportFormat.RAW, overwrite=False)
    print("App source:", folder)
    if app is None:
        print("Creating Resonance AI. This may take a few minutes.")
        definition = App(name=APP_NAME, description=DESCRIPTION, user_api_scopes=["sql"])
        if hasattr(definition, "forward_user_access_token"):
            definition.forward_user_access_token = True
        app = w.apps.create(app=definition).result()
    elif getattr(app.compute_status.state, "value", "") == "STOPPED":
        app = w.apps.start(APP_NAME).result()
    elif getattr(app.compute_status.state, "value", "") != "ACTIVE":
        app = w.apps.wait_get_app_active(name=APP_NAME)
    print("Deploying the app from workspace files…")
    deployment = AppDeployment(source_code_path="/Workspace" + folder)
    w.apps.deploy(app_name=APP_NAME, app_deployment=deployment).result()
    return w.apps.get(APP_NAME).url


app_url = deploy()
print("Open Resonance AI:", app_url)
'''


def build():
    blocks = [INTRO]
    for name in ASSETS:
        source = (ROOT / "resonance_app" / name).read_text(encoding="utf-8")
        if "'''" in source or "# COMMAND ----------" in source:
            raise ValueError(f"Unsupported delimiter in {name}")
        blocks.append(f"files[{name!r}] = r'''{source}'''\n")
    blocks.append(DEPLOY)
    code = "".join(blocks)
    for cell in code.split("# COMMAND ----------"):
        compile(cell, "<notebook>", "exec")
    return code


if __name__ == "__main__":
    (ROOT / "notebooks" / "22_deploy_resonance.py").write_text(build(), encoding="utf-8")

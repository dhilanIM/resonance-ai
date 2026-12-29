import json
import os
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from catalog import CatalogError, Warehouse, handle

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 8192
root = Path(__file__).resolve().parent
settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))


@app.get("/")
def home():
    return send_from_directory(root, "index.html", max_age=0)


@app.get("/health")
def health():
    return "OK"


@app.post("/api/ask")
def ask():
    # The Apps proxy forwards short-lived user authorization on each request.
    # Never put that header in the browser, storage or logs.
    try:
        db = Warehouse(os.environ["DATABRICKS_HOST"], settings["warehouse"],
                       request.headers.get("X-Forwarded-Access-Token"))
        response = jsonify(handle(request.get_json(), settings["vocabulary"], db))
    except CatalogError as exc:
        return jsonify(error=str(exc)), 400
    except (OSError, ValueError, KeyError):
        return jsonify(error="Unable to read the catalog. Check the app and warehouse status."), 502
    response.headers["Cache-Control"] = "no-store"
    return response

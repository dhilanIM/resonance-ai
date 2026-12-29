import json
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from resonance_app.catalog import CatalogError, Warehouse, handle
from scripts.build_app_notebook import ROOT, build


VOCAB = {"genre": ["rock"], "mood": ["sad"], "instrument": ["piano"]}
FIRST = {"genre": "any", "mood": "sad", "instrument": "any"}
BOOK = ROOT / "notebooks/22_deploy_resonance.py"


class AppCatalogTest(unittest.TestCase):
    def test_refine_in_spanish(self):
        db = Mock()
        filters = dict(FIRST, instrument="piano")
        hit = {"track": "track_0044674", "artist": "artist_006120"}
        db.query.side_effect = [[json.dumps(dict(filters, action="search"))], [json.dumps(hit)]]
        body = {"text": "Ahora con piano", "filters": FIRST}
        reply = handle(body, VOCAB, db)
        self.assertEqual(reply["tracks"], [hit])
        self.assertEqual(reply["filters"], filters)
        self.assertIn(json.dumps(FIRST), db.query.call_args_list[0].kwargs["prompt"])
        self.assertEqual(db.query.call_args.kwargs, filters)

    def test_no_inference_for_shortcuts_or_openings(self):
        db = Mock()
        with self.assertRaises(CatalogError):
            handle({"text": "First instrument you hear"}, VOCAB, db)
        with self.assertRaises(CatalogError):
            handle({"action": "profile", "artist": "' OR 1=1"}, VOCAB, db)
        db.query.assert_not_called()
        db.query.return_value = ['{"piano":3}']
        self.assertEqual(handle({"action": "profile", "artist": "artist_350347"}, VOCAB, db)["profile"]["piano"], 3)
        db.query.assert_called_once()

    def test_invalid_model_result_never_reaches_catalog(self):
        for raw in ["bad", '{"action":"search"}', json.dumps(dict(FIRST, action="search", genre="bogus"))]:
            db = Mock()
            db.query.return_value = [raw]
            with self.assertRaises(CatalogError):
                handle({"text": "sad"}, VOCAB, db)
            db.query.assert_called_once()

    def test_sql_scope_and_poll(self):
        with self.assertRaises(CatalogError):
            Warehouse("https://example.org", "sql", None)
        db = Warehouse("example.org", "sql", "test-only")
        db._request = Mock(side_effect=[
            {"status": {"state": "PENDING"}, "statement_id": "test-id"},
            {"status": {"state": "SUCCEEDED"}, "result": {"data_array": [["done"]]}}
        ])
        with patch("resonance_app.catalog.time.sleep"):
            self.assertEqual(db.query("demo", "SELECT :mood", mood="sad"), ["done"])
        self.assertEqual(db._request.call_args_list[0].args[2]["parameters"][0]["value"], "sad")
        self.assertEqual(db._request.call_args.args, ("GET", "/test-id"))


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        self.w = Mock()
        self.w.current_user.me.return_value.user_name = "listener"
        self.w.warehouses.list.return_value = [Obj(name="Test", id="wh", state=None)]
        self.spark = Mock()
        self.spark.sql.return_value.distinct.return_value.collect.return_value = [Obj(tag="rock")]

    def run_book(self):
        modules = {
            "databricks.sdk": Obj(WorkspaceClient=lambda: self.w),
            "databricks.sdk.errors": Obj(NotFound=FileNotFoundError),
            "databricks.sdk.service.apps": Obj(App=Obj, AppDeployment=Obj),
            "databricks.sdk.service.workspace": Obj(ImportFormat=Obj(RAW="RAW")),
        }
        with patch.dict("sys.modules", modules):
            env = {"spark": self.spark, "print": Mock()}
            exec(compile(BOOK.read_text(encoding="utf-8"), str(BOOK), "exec"), env)
            return env

    def test_package_and_deploy(self):
        self.assertEqual(BOOK.read_text(encoding="utf-8"), build())
        self.w.apps.get.side_effect = [FileNotFoundError, Obj(url="https://example.org/")]
        env = self.run_book()
        self.assertEqual(env["app_url"], "https://example.org/")
        self.assertEqual(self.w.apps.create.call_args.kwargs["app"].user_api_scopes, ["sql"])
        source = self.w.apps.deploy.call_args.kwargs["app_deployment"].source_code_path
        self.assertTrue(source.startswith("/Workspace/Users/listener/resonance_app/"))
        self.assertEqual(self.w.workspace.upload.call_count, 7)
        self.assertEqual(set(json.loads(env["files"]["settings.json"])), {"warehouse", "vocabulary"})
        for name in ("app.py", "catalog.py", "gunicorn.conf.py"):
            compile(env["files"][name], name, "exec")

    def test_existing_unrelated_app_is_preserved(self):
        self.w.apps.get.return_value = Obj(description="Other project")
        with self.assertRaisesRegex(ValueError, "another app"):
            self.run_book()
        self.w.workspace.upload.assert_not_called()
        self.w.apps.deploy.assert_not_called()

    def test_no_warehouse_or_ambiguous_warehouse(self):
        self.w.warehouses.list.return_value *= 2
        with self.assertRaisesRegex(ValueError, "one visible"):
            self.run_book()
        self.w.apps.create.assert_not_called()

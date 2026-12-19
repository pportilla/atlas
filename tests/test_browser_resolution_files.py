"""Portable Atlas records in the resolution workspace."""
import json

from tests.browser_support import BrowserCase, expect
from tests.cli_support import ROOT, run_script, shell


def json_file(name, value):
    content = value if isinstance(value, bytes) else json.dumps(value).encode()
    return {"name": name, "mimeType": "application/json", "buffer": content}


class ResolutionFileBrowserTests(BrowserCase):
    def setUp(self):
        super().setUp()
        self.posts = []
        self.errors = []
        self.page.on("request", lambda r: self.posts.append(r) if r.method == "POST" else None)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.goto(self.url)
        self.runs = self.page.locator(".resolution-run")

    def load(self, *files):
        button = self.page.get_by_role("button", name="Import resolutions", exact=True)
        with self.page.expect_file_chooser() as picker:
            button.click()
        self.assertTrue(picker.value.is_multiple())
        picker.value.set_files(list(files))

    def save(self, row):
        with self.page.expect_download() as downloaded:
            row.locator(".run-header").get_by_role("button", name="Download JSON", exact=True).click()
        self.assertTrue(downloaded.value.suggested_filename.endswith(".json"))
        return json.loads(downloaded.value.path().read_bytes())

    def test_import_is_present_on_arrival_and_download_sits_beside_the_result(self):
        importer = self.page.get_by_role("button", name="Import resolutions", exact=True)
        expect(importer).to_be_in_viewport()
        self.page.locator("#run").click()
        row = self.runs.first
        expect(row.locator(".run-status")).to_have_text("Resolved")
        status = row.locator(".run-status").bounding_box()
        download = row.get_by_role("button", name="Download JSON", exact=True)
        expect(download).to_be_in_viewport()
        box = download.bounding_box()
        self.assertGreaterEqual(box["x"], status["x"] + status["width"])
        self.assertAlmostEqual(box["y"] + box["height"] / 2, status["y"] + status["height"] / 2, delta=2)
        row.locator(".run-toggle").click()
        expect(row.locator(".run-body")).to_be_hidden()
        with self.page.expect_download() as result:
            download.click()
        self.assertEqual(result.value.suggested_filename, "resolution-atlas-embedded.json")
        expect(importer).to_be_in_viewport()

    def test_mobile_shortcut_imports_before_scrolling_past_the_form(self):
        self.page.set_viewport_size({"width": 320, "height": 700})
        shortcut = self.page.get_by_role("button", name="Import JSON", exact=True)
        expect(shortcut).to_be_in_viewport()
        with self.page.expect_file_chooser() as picker:
            shortcut.click()
        picker.value.set_files([ROOT / "examples" / f"xy2z3-t6-{mode}.json" for mode in ("embedded", "intrinsic")])
        expect(self.runs).to_have_count(2)
        for row in self.runs.all():
            expect(row.get_by_role("button", name="Download JSON")).to_be_in_viewport()
        self.assertFalse(self.posts)

    def test_batch_keeps_selection_order_and_each_collapsed_row_saves_its_own_record(self):
        self.page.locator("#run").click()
        live = self.runs.last
        expect(live).to_have_attribute("data-state", "completed")
        original = self.save(live)
        self.page.locator("#polynomial").fill("t^2-z^4")
        address = self.page.url
        paths = [ROOT / "examples" / f"xy2z3-t6-{mode}.json" for mode in ("intrinsic", "embedded")]
        self.load(*paths)
        expect(self.runs).to_have_count(3)
        expect(self.runs.locator(".run-mode")).to_have_text(["intrinsic", "embedded", "embedded"])
        expect(live.locator("#result")).to_be_visible()
        for i, path in enumerate(paths):
            row = self.runs.nth(i)
            expect(row.locator(".run-file")).to_contain_text(path.name)
            self.assertEqual(self.save(row), json.loads(path.read_bytes()))
            expect(row.locator(".run-toggle")).to_have_attribute("aria-expanded", "false")
        self.assertEqual(self.page.url, address)
        self.assertEqual(self.save(live), original)

        self.runs.first.locator(".run-toggle").click()
        expect(self.page.locator("#panel-complex .vertex").first).to_be_visible()
        self.page.get_by_role("button", name="Data", exact=True).click()
        expect(self.page.locator(".complex-data")).to_be_visible()
        self.page.locator("#panel-charts summary").first.click()
        self.page.locator(".chart summary").first.click()
        expect(self.page.locator(".chart-body").first).to_contain_text("Strict transform")
        expect(self.page.locator("#polynomial")).to_have_value("t^2-z^4")
        self.assertNotIn("#", self.page.url)
        self.page.set_viewport_size({"width": 320, "height": 780})
        self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 320)
        self.assertEqual(len(self.posts), 1)
        self.assertFalse(self.errors)

    def test_single_download_load_and_native_replay_are_independent_of_the_original_job(self):
        self.page.locator("#zeta").uncheck()
        self.page.locator("#topological").uncheck()
        self.page.locator("#run").click()
        expect(self.runs.last).to_have_attribute("data-state", "completed")
        original = self.save(self.runs.last)
        self.assertEqual(original["schema_version"], 1)
        saved = dict(original, extra_evidence={"integer": 10**120 + 1, "coefficient": "-3/5"})
        self.load(json_file("cusp.json", saved))
        expect(self.runs).to_have_count(2)
        expect(self.runs.first.locator("#result")).to_be_visible()
        expect(self.page.locator("#panel-complex .vertex")).to_have_count(3)
        self.assertEqual(self.save(self.runs.first), saved)
        self.assertEqual(len(self.posts), 1)

        for key in ("monodromy", "topological"):
            self.page.get_by_role("button", name=f"Compute {key} zeta function").click()
            expect(self.runs.first.locator(".run-status")).to_have_text("Resolved")
        self.assertEqual([r.url for r in self.posts[1:]], [self.url + "/api/zetas"] * 2)
        self.assertEqual(self.posts[1].post_data_json["record"], saved)
        updated = self.save(self.runs.first)
        self.assertEqual(updated["monodromy_check"]["status"], "verified")
        self.assertEqual({key: updated[key] for key in saved}, saved)
        self.assertEqual(self.save(self.runs.last), original)
        self.page.reload()
        expect(self.runs).to_have_count(1)
        self.assertEqual(self.save(self.runs.first), original)
        self.assertEqual(len(self.posts), 3)
        self.assertFalse(self.errors)

    def test_mixed_files_report_errors_by_name_and_allow_reselecting_a_file(self):
        script = run_script("""
            x, y = coordinates("x", "y")
            Z = resolve(y^2-x^3)
            print_json(record=Z.record)
        """)
        self.assertEqual(script.returncode, 0, script.stderr)
        record = json.loads(script.stdout)["record"]
        valid = json_file("script.json", script.stdout.encode())
        self.load(json_file("bad.json", b"{"), valid, json_file("future.json", dict(record, schema_version=2)),
                  json_file("input.json", {"polynomial": "x", "variables": ["x"]}),
                  json_file("corrupt.json", dict(record, dual_complex={"vertices": [None], "cells": []})))
        errors = self.page.locator("#load-errors")
        expect(errors.locator("li")).to_have_count(4)
        for name in ("bad", "future", "input", "corrupt"):
            expect(errors).to_contain_text(name + ".json")
        expect(self.runs).to_have_count(1)
        expect(self.page.locator("#workspace-logo")).to_be_hidden()
        self.assertEqual(self.save(self.runs.first), record)
        self.load(json_file("empty.json", []))
        expect(errors).to_contain_text("empty.json")
        expect(self.runs.first.locator("#result")).to_be_visible()
        self.load(valid)
        expect(self.runs).to_have_count(2)
        expect(errors).to_be_hidden()
        self.load(valid)
        expect(self.runs).to_have_count(3)
        self.assertFalse(self.posts)
        self.assertFalse(self.errors)

    def test_imported_job_never_attaches_to_a_running_search_with_the_same_id(self):
        from engine.resolve import resolve

        request = {"polynomial": "y^2-x^3", "variables": ["x", "y"], "mode": "embedded"}
        job = {"id": "live", "request": request, "state": "running"}
        self.page.route("**/api/searches", lambda route: route.fulfill(status=202, json=job))
        self.page.route("**/api/searches/live", lambda route: route.fulfill(json=job))
        self.page.locator("#run").click()
        expect(self.runs.last).to_have_attribute("data-state", "running")
        expect(self.runs.last.get_by_role("button", name="Download JSON")).to_have_count(0)
        finished = dict(job, state="completed", result=resolve(request))
        self.load(json_file("previous-job.json", finished))
        expect(self.runs).to_have_count(2)
        self.assertEqual(self.save(self.runs.first), finished["result"])
        self.runs.first.get_by_role("button", name="Compute monodromy zeta function").click()
        expect(self.page.locator("#panel-zeta .zeta")).to_be_visible()
        self.assertEqual([r.url for r in self.posts], [self.url + "/api/searches", self.url + "/api/zetas"])
        job.update(finished)
        expect(self.runs.last).to_have_attribute("data-state", "completed")
        self.assertEqual(self.save(self.runs.last), finished["result"])
        expect(self.runs.first.locator("#result")).to_be_visible()
        self.assertFalse(self.errors)

    def test_cli_field_and_ideal_records_keep_their_source_and_offer_no_complex_zetas(self):
        for flags, label in ((["y^2-x^3", "--characteristic", "2"], "GF(2)"),
                             (["--gen", "y^2-x^3"], "Global affine")):
            cli = shell([str(ROOT / "atlas"), "resolve", "--vars", "x,y", "--json", *flags])
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.load(json_file("cli.json", cli.stdout.encode()))
            row = self.runs.first
            expect(row.locator(".run-body")).to_contain_text(label)
            expect(row.locator(".run-actions button")).to_have_count(0)
            self.assertEqual(self.save(row), json.loads(cli.stdout))
        self.assertFalse(self.posts)
        self.assertFalse(self.errors)

"""Targeted regression tests for all 22 bugs identified in outputs/project-bug-audit.md."""

from __future__ import annotations

import json
import math
import py_compile
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from werkzeug.serving import make_server

import app as workspace
import guard_epoch_reports
from ingest.models import Document, ExtractedPage
from rag.chunker import chunk_document
from rag.config import RAGConfig, estimate_tokens
from rag.retriever import map_reduce_summarize, map_reduce_summarize_with_status, retrieve_for_attached_files


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class BackendAndPipeline22BugTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for attr, val in (
            ("AUTH_DB_PATH", root / "auth.sqlite3"),
            ("UPLOAD_DIR", root / "uploads"),
            ("SETTINGS_PATH", root / "settings.json"),
        ):
            p = patch.object(workspace, attr, val)
            p.start()
            self.addCleanup(p.stop)
        workspace.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        workspace._init_auth_db()
        with workspace._auth_db() as db:
            db.execute(
                "INSERT INTO users(user_id,email,name,password_hash,is_verified,created_at) "
                "VALUES('u1','u1@example.invalid','User One','unused',1,1)"
            )
        self.client = workspace.app.test_client()
        with self.client.session_transaction() as sess:
            sess.update(user_id="u1", user={"id": "u1", "name": "User One", "email": "u1@example.invalid"}, csrf_token="csrf-1")
        self.headers = {"X-CSRF-Token": "csrf-1"}

    def test_bug04_long_chat_ids_rejected_instead_of_truncated(self):
        id_a = "a" * 80 + "1"
        id_b = "a" * 80 + "2"
        self.assertEqual(
            self.client.put(f"/api/chats/{id_a}", headers=self.headers, json={"id": id_a, "updatedAt": 100, "messages": []}).status_code,
            400,
        )
        self.assertEqual(
            self.client.delete(f"/api/chats/{id_b}", headers=self.headers).status_code,
            400,
        )
        imp = self.client.post(
            "/api/chats/import",
            headers=self.headers,
            json={"chats": [{"id": id_a, "updatedAt": 100, "messages": []}, {"id": "valid-id", "updatedAt": 100, "messages": []}]},
        )
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.json["imported_ids"], ["valid-id"])
        self.assertIn(id_a, imp.json["skipped_invalid"])

    def test_bug05_large_document_map_reduce_processes_all_batches_recursively(self):
        chunks = [{"content": f"UniqueMarkerBatch{i:02d} " + ("word " * 80)} for i in range(15)]
        seen_inputs: list[str] = []

        def fake_summarize(txt: str) -> str:
            seen_inputs.append(txt)
            markers = [f"B{i:02d}" for i in range(15) if f"UniqueMarkerBatch{i:02d}" in txt]
            if markers:
                return "SUM:" + ",".join(markers) + " " + ("detail " * 25)
            return "FINAL:" + txt[:120]

        res = map_reduce_summarize_with_status(chunks, fake_summarize, batch_tokens=120)
        self.assertTrue(res["complete"])
        self.assertGreaterEqual(res["total_batches"], 15)
        self.assertEqual(res["summarized_batches"], res["total_batches"])
        self.assertEqual(res["omitted_batches"], 0)
        joined_seen = "\n".join(seen_inputs)
        for i in range(15):
            self.assertIn(f"UniqueMarkerBatch{i:02d}", joined_seen)

    def test_bug06_clear_all_generation_blocks_delayed_initial_save(self):
        gen0 = self.client.get("/api/chats").json["generation"]
        self.assertEqual(gen0, 0)
        clr = self.client.delete("/api/chats", headers=self.headers)
        self.assertEqual(clr.status_code, 200)
        gen1 = clr.json["generation"]
        self.assertEqual(gen1, 1)

        # Delayed in-flight initial save carrying old generation=0 must be rejected with 409
        delayed = self.client.put(
            "/api/chats/new-chat-1",
            headers=self.headers,
            json={"id": "new-chat-1", "updatedAt": 1000, "syncGeneration": 0, "messages": []},
        )
        self.assertEqual(delayed.status_code, 409)
        self.assertEqual(self.client.get("/api/chats").json["chats"], [])

        # New save with current generation=1 succeeds
        fresh = self.client.put(
            "/api/chats/new-chat-2",
            headers=self.headers,
            json={"id": "new-chat-2", "updatedAt": 1001, "syncGeneration": gen1, "messages": []},
        )
        self.assertEqual(fresh.status_code, 200)

    def test_bug09_future_client_timestamp_clamped_and_revisions_prevent_lockout(self):
        future_2100_ms = 4_102_444_800_000.0
        r1 = self.client.put(
            "/api/chats/clk-1",
            headers=self.headers,
            json={"id": "clk-1", "updatedAt": future_2100_ms, "title": "Future Clock", "messages": []},
        )
        self.assertEqual(r1.status_code, 200)
        rev1 = r1.json["revision"]
        self.assertEqual(rev1, 1)
        self.assertLess(r1.json["updatedAt"], future_2100_ms)

        # Subsequent edit with normal/earlier device clock succeeds when passing matching revision
        r2 = self.client.put(
            "/api/chats/clk-1",
            headers=self.headers,
            json={"id": "clk-1", "updatedAt": 1_700_000_000_000.0, "revision": rev1, "title": "Fixed Clock", "messages": []},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json["revision"], 2)

        # Stale revision is rejected with 409
        r3 = self.client.put(
            "/api/chats/clk-1",
            headers=self.headers,
            json={"id": "clk-1", "updatedAt": 1_800_000_000_000.0, "revision": 1, "title": "Stale", "messages": []},
        )
        self.assertEqual(r3.status_code, 409)

    def test_bug11_duplicate_backup_ids_deduplicated_consistently(self):
        newer = {"id": "dup-1", "updatedAt": 2000, "title": "Newer Title", "messages": []}
        older = {"id": "dup-1", "updatedAt": 1000, "title": "Older Title", "messages": []}
        imp = self.client.post("/api/chats/import", headers=self.headers, json={"chats": [newer, older]})
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.json["imported"], 1)
        self.assertEqual(imp.json["imported_chats"][0]["title"], "Newer Title")
        listed = self.client.get("/api/chats").json["chats"]
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["title"], "Newer Title")

    def test_bug12_oversized_sentence_and_continuous_text_respect_max_tokens(self):
        cfg = RAGConfig(chunk_target_tokens=200, chunk_max_tokens=250, chunk_overlap_tokens=40)
        long_prose = " ".join(f"word{i}" for i in range(1500))  # punctuation-free
        continuous = "A" * 5000
        doc = Document(
            file_id="f12",
            filename="long.txt",
            file_type="txt",
            pages=[ExtractedPage(index=1, kind="page", text=f"{long_prose}\n\n{continuous}")],
        )
        chunks = chunk_document(doc, cfg)
        self.assertGreater(len(chunks), 3)
        for ch in chunks:
            self.assertLessEqual(ch.token_count, cfg.chunk_max_tokens)
            self.assertLessEqual(estimate_tokens(ch.content), cfg.chunk_max_tokens)

    def test_bug13_first_ranked_excerpt_enforces_context_budget(self):
        huge_first = {
            "chunk_index": 0,
            "content": "Alpha target keyword " * 400,
            "token_count": 800,
            "provenance": {"file_id": "f13", "filename": "big.txt", "page": 1, "citation": "big.txt | p.1"},
        }
        res = retrieve_for_attached_files(
            "Alpha target",
            [{"file_id": "f13", "filename": "big.txt", "chunks": [huge_first]}],
            context_tokens_limit=1000,  # 60% budget = 600
        )
        self.assertLessEqual(res["selected_tokens"], 600)
        self.assertEqual(len(res["chunks"]), 1)
        self.assertLessEqual(estimate_tokens(res["chunks"][0]["content"]), 600)

    def test_bug14_repeated_paragraphs_receive_distinct_char_offsets(self):
        para = "Repeated compliance clause for verification testing. " * 15
        text = f"{para}\n\n{para}\n\n{para}"
        doc = Document(
            file_id="f14",
            filename="rep.txt",
            file_type="txt",
            pages=[ExtractedPage(index=1, kind="page", text=text)],
        )
        cfg = RAGConfig(chunk_target_tokens=200, chunk_max_tokens=220, chunk_overlap_tokens=0)
        chunks = chunk_document(doc, cfg)
        self.assertGreaterEqual(len(chunks), 3)
        starts = [c.provenance.char_start for c in chunks]
        ends = [c.provenance.char_end for c in chunks]
        self.assertEqual(len(set(starts)), len(starts))
        self.assertTrue(all(starts[i] < starts[i + 1] for i in range(len(starts) - 1)))
        self.assertTrue(all(ends[i] <= starts[i + 1] + 2 for i in range(len(starts) - 1)))

    def test_bug16_map_reduce_skips_synthesis_when_all_partials_fail(self):
        calls: list[str] = []

        def all_fail(txt: str) -> str:
            calls.append(txt)
            return ""

        chunks = [{"content": f"Part {i} " * 80} for i in range(4)]
        res = map_reduce_summarize_with_status(chunks, all_fail, batch_tokens=100)
        self.assertEqual(res["summary"], "")
        self.assertFalse(res["complete"])
        self.assertEqual(res["summarized_batches"], 0)
        self.assertFalse(any("Synthesize these section summaries" in c for c in calls))

    def test_bug15_and_bug22_multidoc_attribution_and_recomputed_token_usage(self):
        # Upload two doc files via /api/upload so metadata, blobs, and SQLite rows are properly registered
        import io
        fids: list[str] = []
        for fname in ("doc_one.txt", "doc_two.txt"):
            up = self.client.post(
                "/api/upload",
                headers=self.headers,
                data={"files": (io.BytesIO((f"{fname} content " * 400).encode("utf-8")), fname)},
                content_type="multipart/form-data",
            )
            self.assertEqual(up.status_code, 200)
            fids.append(up.json["files"][0]["id"])

        class _FakeResp:
            def __init__(self, status_code=200, json_data=None, lines=None):
                self.status_code = status_code
                self._json = json_data or {}
                self._lines = lines or []
                self.text = ""

            def json(self):
                return self._json

            def iter_lines(self, decode_unicode=True):
                return iter(self._lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_post(url, **kwargs):
            body = kwargs.get("json") or {}
            if body.get("stream") is False:
                return _FakeResp(200, {"message": {"content": "Short combined summary."}})
            done_line = json.dumps({
                "done": True,
                "message": {"content": "Final answer."},
                "eval_count": 12,
                "prompt_eval_count": 99,
            })
            return _FakeResp(200, lines=[done_line])

        with (
            patch.object(workspace, "RAGConfig") as mock_cfg_cls,
            patch.object(workspace.GUARD_PIPELINE, "analyze_prompt", return_value={"verdict": "Safe", "blocked": False}),
            patch.object(workspace.GUARD_PIPELINE, "analyze_sources", return_value={"verdict": "Safe", "blocked": False}),
            patch.object(workspace, "_installed_pretrained_guard", return_value="llama-guard3:1b"),
            patch.object(workspace.GUARD_PIPELINE, "verify_generated_response_policy", return_value=(True, None)),
            patch.object(workspace.requests, "post", side_effect=fake_post),
        ):
            cfg = RAGConfig(map_reduce_threshold_tokens=100)
            mock_cfg_cls.load.return_value = cfg
            resp = self.client.post(
                "/api/chat",
                headers=self.headers,
                json={
                    "messages": [{"role": "user", "content": "Summarize both attached documents."}],
                    "attached_file_ids": fids,
                    "profile": "fast",
                },
            )
            self.assertEqual(resp.status_code, 200)
            resp_text = resp.get_data(as_text=True)
        events = [
            json.loads(line[6:])
            for line in resp_text.splitlines()
            if line.startswith("data: ")
        ]
        sources_ev = next((e for e in events if e.get("type") == "sources"), None)
        usage_ev = next((e for e in events if e.get("type") == "usage"), None)
        done_ev = next((e for e in events if e.get("type") == "done"), None)
        self.assertIsNotNone(sources_ev, f"Missing sources event in {events}")
        self.assertIsNotNone(usage_ev, f"Missing usage event in {events}")
        self.assertIsNotNone(done_ev, f"Missing done event in {events}")

        agg = sources_ev["sources"][0]
        self.assertTrue(agg.get("is_aggregate_summary"))
        self.assertEqual(set(agg.get("file_ids") or []), set(fids))
        self.assertGreater(usage_ev["usage"]["character_count"], 0)
        self.assertEqual(usage_ev["usage"]["file_count"], 2)
        self.assertNotIn("stats", done_ev)

    def test_bug17_and_bug18_epoch_reports_flat_history_and_missing_metrics(self):
        out_root = Path(self.tmp.name) / "vis"
        flat_data = {
            "best_epoch": 2,
            "history": [
                {
                    "epoch": 1,
                    "train_loss": 0.41,
                    "val_accuracy": 0.91,
                    "val_macro_precision": 0.90,
                    "val_macro_recall": 0.89,
                    "val_macro_f1": 0.895,
                    "attack_recall": None,
                    "false_positive_rate": float("nan"),
                },
                {
                    "epoch": 2,
                    "train_loss": 0.22,
                    "val_accuracy": 0.95,
                    "val_macro_precision": 0.94,
                    "val_macro_recall": 0.93,
                    "val_macro_f1": 0.935,
                    "attack_recall": 0.96,
                    "false_positive_rate": 0.03,
                },
            ],
            "test": {
                "label_order": ["Safe", "Unsafe"],
                "per_class": {
                    "Safe": {"precision": 0.95, "recall": 0.97, "f1": 0.96, "support": 100},
                    "Unsafe": {"precision": 0.94, "recall": 0.92, "f1": 0.93, "support": 80},
                },
            },
        }
        (out_root / "promptguard2").mkdir(parents=True)
        guard_epoch_reports.classifier(out_root / "promptguard2", "Prompt Guard 2", flat_data)
        epoch_index = (out_root / "promptguard2" / "epochs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("N/A", epoch_index)
        self.assertTrue((out_root / "promptguard2" / "epochs" / "metrics.csv").exists())
        self.assertTrue((out_root / "promptguard2" / "classes" / "safe" / "validation.png").exists())

    def test_bug19_context_estimate_rejects_non_object_and_malformed_json(self):
        r_list = self.client.post("/api/files/context-estimate", headers=self.headers, json=[1, 2, 3])
        self.assertEqual(r_list.status_code, 400)
        r_bad = self.client.post(
            "/api/files/context-estimate",
            headers={**self.headers, "Content-Type": "application/json"},
            data="{malformed",
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_bug20_pagination_overflow_and_negative_return_400(self):
        self.assertEqual(self.client.get("/api/chats?offset=99999999999999999999999").status_code, 400)
        self.assertEqual(self.client.get("/api/chats?offset=-1").status_code, 400)
        self.assertEqual(self.client.get("/api/chats?limit=99999999999999999999999").status_code, 400)
        self.assertEqual(self.client.get("/api/chats?limit=0").status_code, 400)
        self.assertEqual(self.client.get("/api/chats?offset=abc").status_code, 400)

    def test_bug21_otp_countdown_accounts_for_smtp_delay_and_expiry(self):
        import time as _real_time
        clock = [_real_time.time()]

        def fake_time():
            return clock[0]

        def slow_smtp(email, name, code):
            clock[0] += 45.0  # 45s SMTP delay

        anon = workspace.app.test_client()
        with anon.session_transaction() as sess:
            sess["csrf_token"] = "anon-csrf"
        anon_headers = {"X-CSRF-Token": "anon-csrf"}

        with (
            patch.object(workspace, "_smtp_settings", return_value={"host": "smtp.invalid"}),
            patch.object(workspace, "_send_verification_email", side_effect=slow_smtp),
            patch.object(workspace.time, "time", side_effect=fake_time),
        ):
            r = anon.post(
                "/api/auth/signup",
                headers=anon_headers,
                json={"name": "Alice", "email": "alice@example.invalid", "password": "VeryStrongPassword123!"},
            )
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json["expires_in"], workspace.OTP_TTL_SECONDS - 45)
        self.assertEqual(r.json["resend_in"], 15)

        # Simulate SMTP taking longer than OTP_TTL_SECONDS on resend
        clock[0] += 100.0
        def expired_smtp(email, name, code):
            clock[0] += workspace.OTP_TTL_SECONDS + 10.0

        with (
            patch.object(workspace, "_smtp_settings", return_value={"host": "smtp.invalid"}),
            patch.object(workspace, "_send_verification_email", side_effect=expired_smtp),
            patch.object(workspace.time, "time", side_effect=fake_time),
        ):
            r2 = anon.post(
                "/api/auth/resend",
                headers=anon_headers,
                json={"email": "alice@example.invalid"},
            )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json["expires_in"], 0)
        self.assertEqual(r2.json["resend_in"], 0)


class FrontendPlaywright22BugTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.patchers = [
            patch.object(workspace, "AUTH_DB_PATH", root / "auth.sqlite3"),
            patch.object(workspace, "UPLOAD_DIR", root / "uploads"),
            patch.object(workspace, "SETTINGS_PATH", root / "settings.json"),
        ]
        for p in cls.patchers:
            p.start()
        workspace.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        workspace._init_auth_db()
        with workspace._auth_db() as db:
            db.execute(
                "INSERT INTO users(user_id,email,name,password_hash,is_verified,created_at) "
                "VALUES('pw1','pw1@example.invalid','PW User',?,1,1)",
                (workspace.generate_password_hash("StrongPWPassword123!"),),
            )
        cls.port = _free_port()
        cls.server = make_server("127.0.0.1", cls.port, workspace.app, threaded=True)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=5)
        for p in reversed(cls.patchers):
            p.stop()
        cls.tmp.cleanup()

    def test_frontend_bugs_01_02_03_07_08_10_21_and_syntax(self):
        from playwright.sync_api import sync_playwright

        # Python syntax check across all root & package .py files
        for py_file in sorted(Path(".").glob("*.py")) + sorted(Path("rag").glob("*.py")):
            py_compile.compile(str(py_file), doraise=True)

        with sync_playwright() as p:
            browser = None
            for kwargs in ({"headless": True, "channel": "msedge"}, {"headless": True, "channel": "chrome"}, {"headless": True}):
                try:
                    browser = p.chromium.launch(**kwargs)
                    break
                except Exception:
                    continue
            if browser is None:
                raise RuntimeError("No Playwright browser channel available")
            try:
                context = browser.new_context()
                page = context.new_page()

                # JS syntax check on all 9 JS files in static/js
                for js_file in sorted(Path("static/js").glob("*.js")):
                    src = js_file.read_text(encoding="utf-8")
                    page.evaluate("(code) => { new Function(code); }", src)

                # Sign in through UI
                page.goto(f"{self.base_url}/login", wait_until="networkidle")
                page.fill('#loginForm input[name="email"]', "pw1@example.invalid")
                page.fill('#loginForm input[name="password"]', "StrongPWPassword123!")
                page.click('#loginForm button[type="submit"]')
                page.wait_for_url(f"{self.base_url}/**", timeout=15000)
                page.wait_for_selector("#input", timeout=15000)

                # At phone width, keep the drawer closed initially and keep the composer usable.
                page.set_viewport_size({"width": 320, "height": 667})
                page.wait_for_selector("#sidebar[inert]", state="attached", timeout=5000)
                self.assertEqual(page.locator(".mobile-nav").count(), 0)
                self.assertTrue(page.locator("#menuBtn").is_visible())
                self.assertTrue(page.locator("#input").is_visible())
                page.click("#menuBtn")
                page.wait_for_selector("#sidebar.open:not([inert])")
                self.assertTrue(page.locator("#mainContent").evaluate("el => el.inert"))
                if page.locator("#navToolsTrigger").is_visible():
                    page.click("#navToolsTrigger", timeout=5000)
                    page.wait_for_selector("#navToolsMenu:not([hidden])", timeout=5000)
                    page.keyboard.press("Escape")
                    self.assertTrue(page.locator("#sidebar.open").count())
                    self.assertTrue(page.locator("#navToolsMenu").is_hidden())
                else:
                    page.click("#profileBtn", timeout=5000)
                    page.wait_for_selector("#profileMenu:not([hidden])", timeout=5000)
                    page.keyboard.press("Escape")
                    self.assertTrue(page.locator("#sidebar.open").count())
                    self.assertTrue(page.locator("#profileMenu").is_hidden())
                page.keyboard.press("Escape")
                self.assertEqual(page.evaluate("document.activeElement.id"), "menuBtn")
                self.assertFalse(page.locator("#mainContent").evaluate("el => el.inert"))
                if page.locator("#focusModeBtn").is_visible():
                    page.click("#focusModeBtn")
                else:
                    page.evaluate("window.HYBIM_APP.setFocusMode(true)")
                page.click("#menuBtn")
                page.wait_for_selector("#sidebar.open", state="visible", timeout=5000)
                page.keyboard.press("Escape")
                self.assertEqual(page.locator("html").get_attribute("data-focus-mode"), "true")
                page.keyboard.press("Escape")
                self.assertEqual(page.locator("html").get_attribute("data-focus-mode"), "false")
                page.set_viewport_size({"width": 1280, "height": 720})
                page.wait_for_selector("#sidebar:not([inert])", timeout=5000)

                # Seed two conversations via API & reload
                csrf = page.evaluate("window.HYBIM_CSRF_TOKEN")
                page.evaluate(
                """async (csrf) => {
                  const h = { "Content-Type": "application/json", "X-CSRF-Token": csrf };
                  await fetch("/api/chats/c-ok", { method: "PUT", headers: h, body: JSON.stringify({ id: "c-ok", title: "Chat OK", updatedAt: 2000, messages: [] }) });
                  await fetch("/api/chats/c-fail", { method: "PUT", headers: h, body: JSON.stringify({ id: "c-fail", title: "Chat Fail", updatedAt: 1000, messages: [] }) });
                }""",
                csrf,
                )
                page.reload(wait_until="networkidle")
                if page.locator("#historyChatsBtn").is_visible():
                    page.click("#historyChatsBtn")
                page.wait_for_selector('.chat-item[data-id="c-ok"]', timeout=10000)

                # BUG 02: Delete All confirmation text & cancel preserves chats
                page.evaluate("() => { clearAllChats(); }")
                page.wait_for_selector("#confirmModal:not([hidden])", timeout=5000)
                msg_text = page.text_content("#confirmMessage") or ""
                self.assertIn("entire account", msg_text.lower())
                self.assertIn("synchronized devices", msg_text.lower())
                self.assertIn("2", msg_text)
                page.click("#confirmCancel")
                self.assertEqual(page.locator(".chat-item").count(), 2)
                if page.locator("#historyChatsBtn").is_visible():
                    page.click("#historyChatsBtn")

                # BUG 01 & BUG 03: Bulk delete where c-fail returns 503 and c-ok returns 200
                def handle_bulk_route(route):
                    if route.request.method == "DELETE" and route.request.url.endswith("/c-fail"):
                        route.fulfill(status=503, body=json.dumps({"error": "Unavailable"}))
                    else:
                        route.continue_()

                page.route("**/api/chats/c-fail", handle_bulk_route)
                # Put draft in active c-ok before bulk deleting it
                page.click('.chat-item[data-id="c-ok"]')
                page.click("#historyChatsBtn") if page.locator("#historyChatsBtn").is_visible() else None
                page.fill("#input", "Leakage test draft")
                if not page.locator("#chatSelectToggle").is_visible():
                    page.click("#recentChatsOptionsBtn")
                page.click("#chatSelectToggle")
                page.click('.chat-row[data-id="c-ok"] .chat-select-check')
                page.click('.chat-row[data-id="c-fail"] .chat-select-check')
                page.click("#chatBulkDelete")
                page.wait_for_selector("#confirmModal:not([hidden])", timeout=5000)
                page.click("#confirmOk")
                page.wait_for_timeout(600)

                self.assertEqual(page.locator('.chat-item[data-id="c-ok"]').count(), 0)
                self.assertEqual(page.locator('.chat-item[data-id="c-fail"]').count(), 1)
                self.assertEqual(page.input_value("#input"), "")
                page.unroute("**/api/chats/c-fail", handle_bulk_route)

                # BUG 07: Failed single delete preserves draft on rollback
                page.route("**/api/chats/c-fail", handle_bulk_route)
                page.click("#historyChatsBtn") if page.locator("#historyChatsBtn").is_visible() else None
                page.click('.chat-item[data-id="c-fail"]')
                page.fill("#input", "Important unsent draft")
                page.evaluate("() => { deleteChat('c-fail'); }")
                page.wait_for_timeout(600)
                self.assertEqual(page.locator('.chat-item[data-id="c-fail"]').count(), 1)
                self.assertEqual(page.input_value("#input"), "Important unsent draft")
                page.unroute("**/api/chats/c-fail", handle_bulk_route)

                # BUG 08: Failed sync queues pending entry and retries on online
                retries = []
                unavailable = True
                def handle_sync_fail(route):
                    if route.request.method == "PUT" and route.request.url.endswith("/c-fail"):
                        if unavailable:
                            route.fulfill(status=503, body=json.dumps({"error": "Unavailable"}))
                            return
                        retries.append(route.request.url)
                    route.continue_()
                page.route("**/api/chats/c-fail", handle_sync_fail)
                page.evaluate("""() => {
                  const c = state.chats.find(x => x.id === 'c-fail');
                  if (c) { c.title = 'Retry Sync Title'; _executeChatSync(c); }
                }""")
                page.wait_for_function("() => _pendingSyncRetryTimers.has('c-fail')", timeout=5000)
                pending_count = page.evaluate("Object.keys(_loadPendingSyncMap()).length")
                self.assertGreaterEqual(pending_count, 1)
                unavailable = False
                with page.expect_response(lambda r: r.request.method == "PUT" and r.url.endswith("/c-fail"),
                                          timeout=5000) as retry:
                    timer_active = page.evaluate("""() => {
                      window.dispatchEvent(new Event('online'));
                      return _pendingSyncRetryTimers.has('c-fail');
                    }""")
                self.assertFalse(timer_active)
                self.assertEqual(retry.value.status, 200)
                page.wait_for_function("() => !_chatSyncControllers.has('c-fail')", timeout=5000)
                self.assertEqual(len(retries), 1)
                page.unroute("**/api/chats/c-fail", handle_sync_fail)
                pending_after = page.evaluate("Object.keys(_loadPendingSyncMap()).length")
                self.assertEqual(pending_after, 0)

                # BUG 10: Upload queue pauses when offline
                offline_paused = page.evaluate("""() => {
                  const orig = Object.getOwnPropertyDescriptor(Navigator.prototype, 'onLine');
                  Object.defineProperty(navigator, 'onLine', { configurable: true, get: () => false });
                  _chatUploadQueue.push({ localId: 'fake-offline-1', epoch: _chatUploadEpoch, chatKey: 'c-fail', retryDelayMs: 0 });
                  _drainChatUploadQueue();
                  const remaining = _chatUploadQueue.length;
                  _chatUploadQueue = [];
                  if (orig) Object.defineProperty(navigator, 'onLine', orig);
                  else delete navigator.onLine;
                  return remaining === 1;
                }""")
                self.assertTrue(offline_paused)

                # BUG 21 (frontend): startOtpExpiry(form, 0) shows expired immediately (use unauthenticated context)
                anon_ctx = browser.new_context()
                anon_page = anon_ctx.new_page()
                anon_page.goto(f"{self.base_url}/signup", wait_until="networkidle")
                expired_text = anon_page.evaluate("""() => {
                  const form = document.getElementById('verifyForm');
                  form.hidden = false;
                  startOtpExpiry(0, form);
                  return form.querySelector('[data-otp-expiry]')?.textContent || '';
                }""")
                anon_ctx.close()
                self.assertIn("expired", expired_text.lower())
            finally:
                browser.close()


if __name__ == "__main__":
    unittest.main()

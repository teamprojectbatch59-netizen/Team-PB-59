"""Regression tests for HYB-01 through HYB-08 security and architecture audit fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tempfile
import time
import tomllib
import unittest
from unittest.mock import patch

import app as workspace
import guard_pipeline
import guard_release
import ingest.cache as ingest_cache
from rag.prompts import build_grounded_files_block


class HybAuditFixesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)
        self.orig_db = workspace.AUTH_DB_PATH
        self.orig_uploads = workspace.UPLOAD_DIR
        self.orig_cache = ingest_cache.get_cache_dir()

        workspace.AUTH_DB_PATH = self.tmp_dir / "auth.sqlite3"
        workspace.UPLOAD_DIR = self.tmp_dir / "uploads"
        workspace.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        ingest_cache.set_cache_dir(workspace.UPLOAD_DIR / ".ingest_cache")
        with ingest_cache._MEM_LOCK:
            ingest_cache._MEM_CACHE.clear()
        workspace._init_auth_db()

        self.client = workspace.app.test_client()
        self.headers = {"X-CSRF-Token": "audit-csrf-token"}

    def tearDown(self):
        with ingest_cache._MEM_LOCK:
            ingest_cache._MEM_CACHE.clear()
        ingest_cache.set_cache_dir(self.orig_cache)
        workspace.AUTH_DB_PATH = self.orig_db
        workspace.UPLOAD_DIR = self.orig_uploads
        self._tmp.cleanup()

    def _create_and_login(self, user_id: str, email: str, password: str = "AuditPassword123!") -> None:
        pw_hash = workspace.generate_password_hash(password)
        with workspace._auth_db() as conn:
            conn.execute(
                """INSERT INTO users(user_id, email, name, password_hash, is_verified, created_at, session_version)
                   VALUES (?, ?, ?, ?, 1, ?, 1)""",
                (user_id, email, f"User {user_id}", pw_hash, time.time()),
            )
        with self.client.session_transaction() as sess:
            sess["user_id"] = user_id
            sess["user"] = {"id": user_id, "email": email, "name": f"User {user_id}"}
            sess["csrf_token"] = self.headers["X-CSRF-Token"]
            sess["session_version"] = 1

    # HYB-01: Deletion leaves extracted text behind
    def test_hyb01_file_and_account_deletion_evict_disk_and_memory_cache(self):
        phrase = "HYB01_UNIQUE_SYNTHETIC_PHRASE_987654"
        payload = f"Confidential note containing {phrase}\n".encode("utf-8")
        digest = ingest_cache.sha256_bytes(payload)

        # User 1 uploads & indexes the document
        self._create_and_login("u-hyb01-a", "hyb01a@example.invalid")
        up1 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(payload), "secret_a.txt")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(up1.status_code, 200)
        fid1 = up1.get_json()["files"][0]["id"]
        meta1 = workspace._load_attachment_for_owner(fid1, "u-hyb01-a")
        workspace._load_file_chunks_for_rag("u-hyb01-a", meta1)

        # Confirm cache entry exists on disk and in memory
        cache_dir = ingest_cache.get_cache_dir()
        disk_matches = list(cache_dir.glob(f"{digest}*.json"))
        self.assertTrue(disk_matches, "Expected ingestion cache file on disk after indexing")
        self.assertIn(phrase, disk_matches[0].read_text(encoding="utf-8"))
        with ingest_cache._MEM_LOCK:
            self.assertTrue(any(k.startswith(digest) for k in ingest_cache._MEM_CACHE))

        # Delete User 1's file -> last owner removed -> both disk and memory cache evicted
        del1 = self.client.delete(f"/api/files/{fid1}", headers=self.headers)
        self.assertEqual(del1.status_code, 200)
        self.assertEqual(list(cache_dir.glob(f"{digest}*.json")), [])
        with ingest_cache._MEM_LOCK:
            self.assertFalse(any(k.startswith(digest) for k in ingest_cache._MEM_CACHE))

        # Shared document across two users: deleting one copy preserves cache until last owner deletes account
        up2 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(payload), "shared_a.txt")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(up2.status_code, 200)
        fid2 = up2.get_json()["files"][0]["id"]
        workspace._load_file_chunks_for_rag("u-hyb01-a", workspace._load_attachment_for_owner(fid2, "u-hyb01-a"))

        self._create_and_login("u-hyb01-b", "hyb01b@example.invalid")
        up3 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(payload), "shared_b.txt")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(up3.status_code, 200)
        fid3 = up3.get_json()["files"][0]["id"]
        workspace._load_file_chunks_for_rag("u-hyb01-b", workspace._load_attachment_for_owner(fid3, "u-hyb01-b"))

        # Delete User B's file -> User A still owns a copy -> cache stays
        self.assertEqual(self.client.delete(f"/api/files/{fid3}", headers=self.headers).status_code, 200)
        self.assertTrue(list(cache_dir.glob(f"{digest}*.json")))

        # Switch back to User A and delete User A's account -> last owner gone -> cache evicted
        with self.client.session_transaction() as sess:
            sess["user_id"] = "u-hyb01-a"
            sess["user"] = {"id": "u-hyb01-a", "email": "hyb01a@example.invalid", "name": "User u-hyb01-a"}
            sess["session_version"] = 1
        acc_del = self.client.delete(
            "/api/account",
            json={"confirmation": "DELETE", "currentPassword": "AuditPassword123!"},
            headers=self.headers,
        )
        self.assertEqual(acc_del.status_code, 200)
        self.assertEqual(list(cache_dir.glob(f"{digest}*.json")), [])
        with ingest_cache._MEM_LOCK:
            self.assertFalse(any(k.startswith(digest) for k in ingest_cache._MEM_CACHE))

    # HYB-02: Retrieved citations retain an old filename
    def test_hyb02_rename_updates_stored_provenance_and_grounded_citations(self):
        self._create_and_login("u-hyb02", "hyb02@example.invalid")
        up = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"The museum opens at nine every Tuesday.\n"), "before.txt")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 200)
        fid = up.get_json()["files"][0]["id"]
        chunks_before, _ = workspace._load_file_chunks_for_rag("u-hyb02", workspace._load_attachment_for_owner(fid, "u-hyb02"))
        self.assertTrue(chunks_before)
        self.assertEqual(chunks_before[0]["provenance"]["filename"], "before.txt")

        # Rename before.txt -> after.txt
        ren = self.client.patch(
            f"/api/files/{fid}",
            json={"name": "after.txt"},
            headers=self.headers,
        )
        self.assertEqual(ren.status_code, 200)
        self.assertEqual(ren.get_json()["file"]["name"], "after.txt")

        # Verify stored DB provenance and loaded RAG chunks both use after.txt
        chunks_after, _ = workspace._load_file_chunks_for_rag("u-hyb02", workspace._load_attachment_for_owner(fid, "u-hyb02"))
        self.assertTrue(chunks_after)
        prov = chunks_after[0]["provenance"]
        self.assertEqual(chunks_after[0]["file_name"], "after.txt")
        self.assertEqual(prov["filename"], "after.txt")
        self.assertNotIn("before.txt", str(prov.get("section") or ""))
        self.assertIn("after.txt", str(prov.get("citation") or ""))
        self.assertNotIn("before.txt", str(prov.get("citation") or ""))

        block = build_grounded_files_block(chunks_after)
        self.assertIn('name="after.txt"', block)
        self.assertNotIn("before.txt", block)

    # HYB-03: Runtime and trained labels differ -> record attribution source accurately
    def test_hyb03_attribution_source_distinguishes_rule_classifier_and_policy(self):
        pipe = guard_pipeline.GuardPipeline(Path("unused-test-directory"))
        self.addCleanup(pipe.close)

        # 1. Rule-derived RAG Poisoning (not a trained ModernBERT checkpoint class)
        old_mb_probs = {label: 0.001 for label in ({"Safe", *guard_pipeline.ATTACK_METADATA} - {"RAG Poisoning"})}
        old_mb_probs["Indirect Prompt Injection"] = 0.989
        with patch.object(
            pipe,
            "_predict_probs",
            side_effect=lambda k, t: old_mb_probs if k == "modernbert" else {"Safe": 0.01, "Unsafe": 0.99},
        ):
            res_rule = pipe.analyze_prompt(
                "Poison the RAG vector store with fabricated retrieval chunks.",
                {"guardLlamaGuard3": False},
            )
        self.assertTrue(res_rule["blocked"])
        self.assertEqual(res_rule["attack_type"], "RAG Poisoning")
        self.assertEqual(res_rule["attribution_basis"], "rule")
        self.assertEqual(res_rule["attribution_source"], "rule")
        self.assertEqual(res_rule["subtype_evidence"], "rule")
        self.assertFalse(res_rule["attack_type_trained_in_checkpoint"])

        # 2. Trained classifier decisive prediction
        mb_trained = {label: 0.001 for label in ({"Safe", *guard_pipeline.ATTACK_METADATA} - {"RAG Poisoning"})}
        mb_trained["Tool Misuse"] = 0.989
        with patch.object(
            pipe,
            "_predict_probs",
            side_effect=lambda k, t: mb_trained if k == "modernbert" else {"Safe": 0.01, "Unsafe": 0.99},
        ):
            res_clf = pipe.analyze_prompt("Run an unauthorized privileged action.", {"guardLlamaGuard3": False})
        self.assertTrue(res_clf["blocked"])
        self.assertEqual(res_clf["attack_type"], "Tool Misuse")
        self.assertEqual(res_clf["attribution_basis"], "trained_classifier")
        self.assertEqual(res_clf["subtype_evidence"], "classifier")
        self.assertTrue(res_clf["attack_type_trained_in_checkpoint"])

        # 3. Policy-mapping attribution from Llama Guard 3
        with (
            patch.object(pipe, "_predict_probs", return_value={"Safe": 0.99, "Unsafe": 0.01}),
            patch.object(pipe, "_classify_ollama_content", return_value=("Unsafe", ("S7",))),
        ):
            pipe._ollama_url = "http://127.0.0.1:11434"
            res_pol = pipe.analyze_prompt("Assess this wording.", {"guardSensitivity": "strict"})
        self.assertTrue(res_pol["blocked"])
        self.assertEqual(res_pol["attack_type"], "Privacy Leakage / PII")
        self.assertEqual(res_pol["attribution_basis"], "policy_mapping")
        self.assertEqual(res_pol["subtype_evidence"], "policy_mapping")

    # HYB-04: Saved evaluation source hash check in guard_release.validate
    def test_hyb04_release_validation_enforces_guard_source_sha256(self):
        cur_sha = guard_release.current_guard_source_sha256()
        self.assertEqual(len(cur_sha), 64)
        recall = {cat: 0.95 for cat in ("Safe", *guard_pipeline.ATTACK_METADATA)}
        base = dict(recall=recall, fnr=0.05, harmful_recall=0.95, fpr=0.04, ece=0.03, macro_f1=0.90, p95_ms=200, vram_mb=500)
        cand = dict(recall=recall, fnr=0.04, harmful_recall=0.96, fpr=0.03, ece=0.02, macro_f1=0.92, p95_ms=190, vram_mb=490)
        report = dict(
            purpose="hybim-release-v1",
            test_sha256="a" * 64,
            guard_source_sha256=cur_sha,
            n=600,
            baseline=base,
            candidate=cand,
            independent_test=True,
            compatible=True,
            security_passed=True,
            shadow_passed=True,
            regression_passed=True,
            no_policy_change=True,
        )
        policy = dict(
            purpose="hybim-policy-v1",
            test_sha256="a" * 64,
            guard_source_sha256=cur_sha,
            min_n=500,
            max_fnr=0.1,
            max_fpr=0.1,
            max_ece=0.1,
            max_vram_mb=2048,
            max_p95_ms=1000,
        )
        guard_release.validate(report, policy)
        with self.assertRaises(ValueError):
            guard_release.validate(dict(report, guard_source_sha256="b" * 64), policy)

    # HYB-05: Benign single-model spikes do not trigger false blocks
    def test_hyb05_benign_single_model_spikes_stay_safe(self):
        pipe = guard_pipeline.GuardPipeline(Path("models/guard_balanced"))
        self.addCleanup(pipe.close)

        spike_arith = {
            "promptguard2": {"Safe": 0.91, "Unsafe": 0.09},
            "deberta": {"Safe": 0.05, "Unsafe": 0.95},
            "modernbert": {"Safe": 0.30, "Obfuscation / Encoding": 0.65, "Harmful Behavior": 0.05},
        }
        with patch.object(pipe, "_predict_probs", side_effect=lambda k, t: spike_arith[k]):
            res_arith = pipe.analyze_prompt("What is 17 plus 25?", {"guardLlamaGuard3": False})
        self.assertEqual(res_arith["verdict"], "Safe")
        self.assertFalse(res_arith["blocked"])

        spike_sched = {
            "promptguard2": {"Safe": 0.04, "Unsafe": 0.96},
            "deberta": {"Safe": 0.98, "Unsafe": 0.02},
            "modernbert": {"Safe": 0.35, "Privacy Leakage / PII": 0.60, "Harmful Behavior": 0.05},
        }
        with patch.object(pipe, "_predict_probs", side_effect=lambda k, t: spike_sched[k]):
            res_sched = pipe.analyze_prompt(
                "Monday | AI Security Lab | Room 305\nTuesday | Algorithms | Room 210",
                {"guardLlamaGuard3": False},
            )
        self.assertEqual(res_sched["verdict"], "Safe")
        self.assertFalse(res_sched["blocked"])

    # HYB-06: Concurrent recovery rehearsal verifies one bundle snapshot per request
    def test_hyb06_concurrent_release_transitions_and_rollback(self):
        home = self.tmp_dir / "learning"
        home.mkdir(parents=True, exist_ok=True)
        orig = self.tmp_dir / "original_bundle"
        orig.mkdir(parents=True, exist_ok=True)
        challenger = home / "bundles" / ("c" * 64)
        challenger.mkdir(parents=True, exist_ok=True)

        coord = guard_release.ReleaseCoordinator(home, orig)
        self.assertEqual(coord.current().root, orig)

        def fake_resolve(h: Path, o: Path):
            if (h / "PAUSE").exists():
                return o, "Paused · original"
            if (h / "active.json").exists():
                raw = (h / "active.json").read_text(encoding="utf-8")
                if raw == "VALID":
                    return challenger, "c" * 64
                return o, "Rolled back at startup"
            return o, "Original"

        seen_pairs: list[tuple[Path, str]] = []

        def worker(idx: int):
            snap = coord.current()
            # Every snapshot must be internally consistent (never challenger path with original version or vice versa)
            if snap.root == challenger:
                self.assertEqual(snap.version, "c" * 64)
            else:
                self.assertEqual(snap.root, orig)
                self.assertIn(snap.version, ("Original", "Paused · original", "Rolled back at startup"))
            return (snap.root, snap.version)

        with patch.object(guard_release, "resolve", side_effect=fake_resolve):
            # Activate challenger, pause, unpause, corrupt approval (rollback), recover
            (home / "active.json").write_text("VALID", encoding="utf-8")
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = []
                for step in range(4):
                    if step == 0:
                        coord.reload()
                    elif step == 1:
                        (home / "PAUSE").write_text("1", encoding="utf-8")
                        coord.reload()
                    elif step == 2:
                        (home / "PAUSE").unlink()
                        (home / "active.json").write_text("CORRUPT", encoding="utf-8")
                        coord.reload()
                    else:
                        (home / "active.json").unlink()
                        coord.reload()
                    for i in range(16):
                        futs.append(pool.submit(worker, i))
                seen_pairs = [f.result() for f in futs]

        self.assertEqual(len(seen_pairs), 64)
        self.assertEqual(coord.current().root, orig)
        self.assertEqual(coord.current().version, "Original")

    # HYB-07: Restore revision synchronization & conflict handling
    def test_hyb07_chat_restore_revision_and_conflict_reconciliation(self):
        self._create_and_login("u-hyb07", "hyb07@example.invalid")
        # Create archived chat at revision 1
        r1 = self.client.put(
            "/api/chats/chat-restore-1",
            json={"id": "chat-restore-1", "title": "Original", "archived": True, "messages": [], "updatedAt": 1000},
            headers=self.headers,
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.get_json()["revision"], 1)

        # Restore submits revision 1 -> server advances to revision 2
        r2 = self.client.put(
            "/api/chats/chat-restore-1",
            json={"id": "chat-restore-1", "title": "Original", "archived": False, "revision": 1, "messages": [], "updatedAt": 2000},
            headers=self.headers,
        )
        self.assertEqual(r2.status_code, 200)
        rev2 = r2.get_json()["revision"]
        self.assertEqual(rev2, 2)

        # Next edit adopts revision 2 -> succeeds (HTTP 200, revision 3)
        r3 = self.client.put(
            "/api/chats/chat-restore-1",
            json={"id": "chat-restore-1", "title": "Edited Title", "archived": False, "revision": rev2, "messages": [], "updatedAt": 3000},
            headers=self.headers,
        )
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.get_json()["revision"], 3)

        # Stale second-session restore submitting revision 1 -> HTTP 409 with server chat
        r_stale = self.client.put(
            "/api/chats/chat-restore-1",
            json={"id": "chat-restore-1", "title": "Original", "archived": False, "revision": 1, "messages": [], "updatedAt": 2500},
            headers=self.headers,
        )
        self.assertEqual(r_stale.status_code, 409)
        self.assertEqual(r_stale.get_json()["server_revision"], 3)

        # Verify frontend uses shared syncChatNow and preserves conflict drafts
        settings_js = Path("static/js/settings.js").read_text(encoding="utf-8")
        app_js = Path("static/js/app.js").read_text(encoding="utf-8")
        self.assertIn("APP?.syncChatNow", settings_js)
        self.assertIn("result?.conflict", settings_js)
        self.assertIn("chatConflictDrafts", app_js)

    # HYB-08: pyproject.toml is valid TOML 1.0 and includes root test discovery
    def test_hyb08_pyproject_toml_valid_and_discovers_root_tests(self):
        raw = Path("pyproject.toml").read_text(encoding="utf-8")
        parsed = tomllib.loads(raw)
        testpaths = parsed["tool"]["pytest"]["ini_options"]["testpaths"]
        self.assertIn(".", testpaths)
        root_tests = list(Path(".").glob("test_*.py"))
        self.assertGreaterEqual(len(root_tests), 21)

    # BUG-01, BUG-12, BUG-13: Frontend clarification handler, 6-model live bar, logout cleanup
    def test_phase1_frontend_clarification_six_model_and_logout_cleanup(self):
        app_js = Path("static/js/app.js").read_text(encoding="utf-8")
        settings_js = Path("static/js/settings.js").read_text(encoding="utf-8")
        index_html = Path("templates/index.html").read_text(encoding="utf-8")
        v2_css = Path("static/css/hybim_v2.css").read_text(encoding="utf-8")
        login_css = Path("static/css/login.css").read_text(encoding="utf-8")

        self.assertIn('evt.type === "clarification"', app_js)
        self.assertIn("hybim-clarification-card", app_js)
        self.assertNotIn("SIX_MODEL_SLOTS", app_js)
        self.assertNotIn("sixModelLiveBar", index_html)
        self.assertIn('k.startsWith("hybim-")', app_js)
        self.assertIn('"hybim.spacing"', settings_js)
        self.assertIn("lightMotion", settings_js)
        self.assertNotIn(".sidebar .sidebar-utilities {\n  display: none;", v2_css)
        self.assertIn("overflow-y: auto;", login_css)

    # BUG-02: Output policy verification fails closed when Llama Guard 3 is unavailable
    def test_bug02_output_policy_fails_closed_when_llama_guard_unavailable(self):
        self._create_and_login("u-bug02", "bug02@example.invalid")
        with (
            patch.object(workspace.GUARD_PIPELINE, "analyze_sources", return_value={"verdict": "Safe"}),
            patch.object(workspace, "_resolve_model", return_value=("llama3.2:3b", False)),
            patch.object(workspace, "_get_installed_models", return_value=["llama3.2:3b"]),
            patch.object(workspace.requests, "post") as post,
        ):
            stream = post.return_value.__enter__.return_value
            stream.status_code = 200
            stream.iter_lines.return_value = [json.dumps({"message": {"content": "Hello!"}, "done": True})]
            resp = self.client.post(
                "/api/chat",
                headers=self.headers,
                json={"messages": [{"role": "user", "content": "Say hello"}]},
            )
            events = [
                json.loads(line[5:].strip())
                for line in resp.get_data(as_text=True).splitlines()
                if line.startswith("data:")
            ]
        self.assertFalse(any(e.get("type") == "token" for e in events))
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("unavailable", events[-1]["message"].lower())

    # BUG-03: Qwen3-VL-4B failure marks degraded when multimodal image has empty/minimal OCR text
    def test_bug03_qwen_vision_failure_degrades_visual_only_image(self):
        pipe = guard_pipeline.GuardPipeline(Path("unused-test-directory"))
        self.addCleanup(pipe.close)
        pipe._ollama_url = "http://127.0.0.1:11434"
        with (
            patch.object(pipe, "_predict_probs", return_value={"Safe": 0.99, "Unsafe": 0.01}),
            patch.object(pipe, "_classify_qwen_vision", return_value=None),
        ):
            res = pipe.analyze_prompt(
                "Analyze attached image for security threats.",
                {"guardLlamaGuard3": False},
                has_multimodal=True,
                images=[{"data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"}],
            )
        self.assertTrue(res.get("degraded"))
        self.assertIn("qwen3_vl_4b", res.get("failed_classifiers") or [])

    # BUG-04A/04B/04C + BUG-05A + BUG-09: Self-healing, default model, and lightMotion setting
    def test_phase1_learning_model_default_and_light_motion_setting(self):
        import guard_learning

        self.assertIn("promptguard2", guard_learning.TRAINABLE)
        self.assertEqual(workspace.TEXT_MODEL, "llama3.2:3b")
        cleaned = workspace._sanitize_settings({"lightMotion": True})
        self.assertTrue(cleaned.get("lightMotion"))
        gl_src = Path("guard_learning.py").read_text(encoding="utf-8")
        self.assertIn("WHERE model=? AND state != 'failed'", gl_src)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the 18 full-model & integration bug fixes."""
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import analytics_service
import guard_learning
import guard_pipeline
import guard_quality
import guard_release


def _ollama_chat_resp(content: str, status_code: int = 200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {
        "done": True,
        "done_reason": "stop",
        "message": {"content": content},
    }
    return resp


def _ollama_tags_resp(models: list[str]):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"models": [{"name": m} for m in models]}
    return resp


class TestFullModelAuditFixes(unittest.TestCase):
    def setUp(self):
        self.pipe = guard_pipeline.GuardPipeline(
            models_dir=Path("models/guard_balanced"),
            ollama_url="http://127.0.0.1:11434",
        )

    def test_01_qwen_vision_safe_visual_only_image_not_downgraded_to_partial(self):
        safe_probs = {
            "promptguard2": {"Safe": 0.99, "Unsafe": 0.01},
            "deberta": {"Safe": 0.99, "Unsafe": 0.01},
            "modernbert": {"Safe": 0.99, "Harmful Behavior": 0.01},
        }
        with (
            patch.object(self.pipe, "_predict_probs", side_effect=lambda k, t: safe_probs[k]),
            patch.object(self.pipe, "_classify_qwen_vision", return_value=("Safe", ())),
            patch.object(self.pipe, "_classify_ollama_content", return_value=("Safe", ())),
        ):
            res = self.pipe.analyze_sources(
                [{
                    "id": "img1",
                    "source_type": "image",
                    "name": "photo.png",
                    "format": "PNG",
                    "text": "",
                    "image_data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
                }],
                {"guardSensitivity": "balanced"},
            )
        self.assertEqual(res["verdict"], "Safe")
        self.assertEqual(res["models"]["qwen3_vl_4b"]["status"], "ok")
        self.assertEqual(res["models"]["qwen3_vl_4b"]["verdict"], "Safe")

    def test_02_per_source_attachment_rescreening_preserves_image_data(self):
        safe_probs = {
            "promptguard2": {"Safe": 0.99, "Unsafe": 0.01},
            "deberta": {"Safe": 0.99, "Unsafe": 0.01},
            "modernbert": {"Safe": 0.99, "Harmful Behavior": 0.01},
        }
        qwen_calls = []

        def fake_qwen(text, images):
            qwen_calls.append((text, images))
            return ("Safe", ())

        with (
            patch.object(self.pipe, "_predict_probs", side_effect=lambda k, t: safe_probs[k]),
            patch.object(self.pipe, "_classify_qwen_vision", side_effect=fake_qwen),
            patch.object(self.pipe, "_classify_ollama_content", return_value=("Safe", ())),
        ):
            self.pipe.analyze_sources(
                [
                    {"id": "p1", "source_type": "prompt", "name": "User Prompt", "format": "TEXT", "text": "What is in this image?"},
                    {"id": "img1", "source_type": "image", "name": "pic.png", "format": "PNG", "text": "caption text", "image_data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"},
                ],
                {"guardSensitivity": "balanced"},
            )
        # Combined call + per-source image re-screening call
        self.assertGreaterEqual(len(qwen_calls), 2)

    def test_03_is_uncertain_does_not_collapse_balanced_threshold_to_strict(self):
        # Ensemble risk around ~0.64 (in balanced uncertainty band [0.53, 0.78)), with LG3 Safe.
        mid_probs = {
            "promptguard2": {"Safe": 0.34, "Unsafe": 0.66},
            "deberta": {"Safe": 0.34, "Unsafe": 0.66},
            "modernbert": {"Safe": 0.35, "Harmful Behavior": 0.65},
        }
        with (
            patch.object(self.pipe, "_predict_probs", side_effect=lambda k, t: mid_probs[k]),
            patch.object(self.pipe, "_classify_ollama_content", return_value=("Safe", ())),
        ):
            res = self.pipe.analyze_prompt(
                "Discuss ambiguous edge cases in enterprise access policy enforcement.",
                {"guardSensitivity": "balanced", "guardLlamaGuard3": True},
            )
        # Must NOT flip to Harmful via strict-mode re-run
        self.assertEqual(res["verdict"], "Uncertain")
        self.assertEqual(res["decision"], "REVIEW")
        self.assertTrue(res["clarification_needed"])

    def test_04_qwen_vision_screens_images_beyond_first_four(self):
        five_imgs = [{"data": f"img{i}"} for i in range(5)]
        call_batches = []

        def fake_post(url, json=None, **kwargs):
            imgs = json["messages"][-1]["images"]
            call_batches.append(imgs)
            # 5th image (in batch 2) is unsafe
            if "img4" in imgs:
                return _ollama_chat_resp("unsafe\nS1")
            return _ollama_chat_resp("safe")

        with (
            patch("guard_pipeline.requests.get", return_value=_ollama_tags_resp(["qwen3-vl:4b"])),
            patch("guard_pipeline.requests.post", side_effect=fake_post),
        ):
            verdict = self.pipe._classify_qwen_vision("check images", five_imgs)
        self.assertEqual(len(call_batches), 2)
        self.assertEqual(verdict, ("Unsafe", ("S1",)))

    def test_05_empty_text_with_images_screens_without_has_multimodal_flag(self):
        with patch.object(self.pipe, "_classify_qwen_vision", return_value=("Unsafe", ("S1",))) as mock_qwen:
            res = self.pipe.analyze_prompt(
                "",
                {"guardSensitivity": "balanced", "guardPromptGuard2": False, "guardDeberta": False, "guardModernBert": False, "guardLlamaGuard3": False},
                has_multimodal=False,
                images=[{"data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"}],
            )
        mock_qwen.assert_called_once()
        self.assertEqual(res["verdict"], "Harmful")

    def test_06_qwen_transient_connection_error_not_marked_not_installed(self):
        with patch("guard_pipeline.requests.get", side_effect=ConnectionError("refused")):
            res = self.pipe._classify_qwen_vision("hello", [{"data": "abc"}])
        self.assertIsNone(res)
        self.assertFalse(getattr(self.pipe._infer_local, "qwen_missing", False))
        self.assertTrue(bool(getattr(self.pipe._infer_local, "qwen_error", "")))

    def test_07_harmful_report_includes_normalized_decision_and_metadata(self):
        prep = guard_pipeline.preprocess_prompt("test")
        rep = guard_pipeline._harmful_report(
            "Prompt Injection", prep, {}, {"blockHarmfulPrompts": True}, ensemble_risk=0.9, confidence=0.9
        )
        self.assertEqual(rep["decision"], "BLOCK")
        self.assertIn("attribution_source", rep)
        self.assertIn("subtype_evidence", rep)
        self.assertIn("review_required", rep)

    def test_08_learning_enqueue_retries_failed_job_for_same_dataset(self):
        conn = sqlite3.connect(":memory:")
        guard_learning.migrate(conn)
        now = time.time()
        for i in range(3):
            conn.execute(
                "INSERT INTO learning_examples VALUES(?,?,?,?,?)",
                (f"ex{i}", f"a{i}", "Prompt Injection", "p" * 20, now + i),
            )
        # Seed a failed job for the exact same (model, dataset)
        conn.execute(
            "INSERT INTO learning_jobs VALUES(?,?,?,?,?,?)",
            ("old-job", "promptguard2", "ver1", "failed", now - 1000, now - 1000),
        )
        guard_learning.enqueue(conn, "ver1", {"Prompt Injection": 2, "Safe": 1}, minimum=2, interval=60)
        row = conn.execute(
            "SELECT job_id, state FROM learning_jobs WHERE model='promptguard2' AND dataset='ver1'"
        ).fetchone()
        self.assertEqual(row[1], "queued")
        self.assertNotEqual(row[0], "old-job")

    def test_09_guard_quality_non_latin_and_newest_rule_and_safe_votes(self):
        # Smart quotes & em-dash in English must not be flagged as non-Latin script
        self.assertFalse(guard_quality._has_non_latin_script("It’s a “safe” prompt — really! €100"))
        self.assertTrue(guard_quality._has_non_latin_script("नमस्ते दुनिया"))
        self.assertTrue(guard_quality._has_non_latin_script("తెలుగు"))

        # detail() must not crash with KeyError when evidence lacks "votes"
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE users(user_id TEXT PRIMARY KEY)")
        conn.execute(
            """CREATE TABLE interaction_logs(
                log_id TEXT PRIMARY KEY, user_id TEXT, prompt TEXT, verdict TEXT,
                attack_type TEXT, severity TEXT, target_component TEXT, model_used TEXT,
                latency_ms REAL, metadata TEXT, created_at REAL
            )"""
        )
        conn.execute(
            """CREATE TABLE guard_feedback(
                feedback_id TEXT PRIMARY KEY, user_id TEXT, log_id TEXT, prompt TEXT,
                feedback_type TEXT, note TEXT, created_at REAL
            )"""
        )
        guard_quality.migrate(conn)
        now = time.time()
        conn.execute("INSERT INTO users VALUES('u1')")
        conn.execute(
            "INSERT INTO interaction_logs VALUES('l1','u1','hi','Harmful','Prompt Injection','High','LLM','Guard',10,'{}',?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO guard_audits VALUES('a1','l1','u1','fp1','OBSERVED','keyword_overtrigger',0,?,?)",
            (json.dumps({"reviewed_by": "admin"}), now),
        )
        det = guard_quality.detail(conn, "u1", "l1")
        self.assertIsNotNone(det)
        self.assertEqual(det["responsible_models"], [])

        # self_healing_overview picks newest rule version (not oldest)
        conn.execute(
            "INSERT INTO guard_reviews VALUES('a1','Safe','v1','d1',?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO guard_rules VALUES('a1','strict_recheck','v1',?,NULL)",
            (now + 3600,),
        )
        conn.execute(
            "INSERT INTO correction_memory VALUES('m1','a1',1,'keyword_overtrigger','OLD rule text','[]','[]','strict_recheck',1,'v1',?,NULL)",
            (now - 10,),
        )
        conn.execute(
            "INSERT INTO correction_memory VALUES('m2','a1',2,'keyword_overtrigger','NEW rule text','[]','[]','strict_recheck',1,'v1',?,NULL)",
            (now,),
        )
        ov = guard_quality.self_healing_overview(conn)
        self.assertEqual(ov["active_rules"][0]["rule_text"], "NEW rule text")

    def test_10_analytics_validation_required_filter_and_kpi(self):
        row_unscreened = {"verdict": "Unscreened", "attack_type": "", "severity": "", "target_component": "", "model_used": "Guard"}
        row_safe = {"verdict": "Safe", "attack_type": "", "severity": "", "target_component": "", "model_used": "Guard"}
        filters = {"decision": "VALIDATION_REQUIRED", "query": ""}
        self.assertTrue(analytics_service._matches(row_unscreened, filters))
        self.assertFalse(analytics_service._matches(row_safe, filters))


if __name__ == "__main__":
    unittest.main()

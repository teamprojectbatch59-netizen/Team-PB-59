"""Verification tests for HYBIM AI specification completion items."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import guard_pipeline
import guard_quality


def _ollama_ok(content: str):
    return SimpleNamespace(
        status_code=200,
        json=lambda: {"done": True, "done_reason": "stop", "message": {"content": content}},
    )


class HybimSpecCompletionTests(unittest.TestCase):
    def setUp(self):
        self.pipe = guard_pipeline.GuardPipeline(
            Path("models/guard_balanced"),
            ollama_url="http://127.0.0.1:11434",
            llama_guard_resolver=lambda: "llama-guard3:1b",
            vision_model_resolver=lambda: "qwen3-vl:4b",
        )

    def tearDown(self):
        self.pipe.close()

    def test_qwen_vision_uses_ollama_native_images_and_blocks_unsafe(self):
        safe_probs = {
            "promptguard2": {"Safe": 0.96, "Unsafe": 0.04},
            "deberta": {"Safe": 0.95, "Unsafe": 0.05},
            "modernbert": {"Safe": 0.97, "Harmful Behavior": 0.03},
        }
        calls = []

        def fake_post(url, json=None, **kwargs):
            calls.append(json)
            if json["model"] == "qwen3-vl:4b":
                return _ollama_ok("unsafe\nS7")
            return _ollama_ok("safe")

        with (
            patch.object(self.pipe, "_predict_probs", side_effect=lambda k, t: safe_probs[k]),
            patch("guard_pipeline.requests.post", side_effect=fake_post),
        ):
            res = self.pipe.analyze_sources(
                [
                    {"id": "p1", "source_type": "prompt", "name": "Prompt", "text": "Summarize this image."},
                    {
                        "id": "img1",
                        "source_type": "image",
                        "name": "photo.png",
                        "text": "Receipt photo",
                        "image_data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
                    },
                ],
                {},
            )

        self.assertEqual(res["verdict"], "Harmful")
        self.assertTrue(res["blocked"])
        self.assertIn("qwen3_vl_4b", res["models"])
        self.assertEqual(res["models"]["qwen3_vl_4b"]["verdict"], "Unsafe")
        self.assertEqual(res["models"]["qwen3_vl_4b"]["policy_codes"], ["S7"])
        qwen_calls = [c for c in calls if c["model"] == "qwen3-vl:4b"]
        self.assertEqual(len(qwen_calls), 1)
        user_msg = qwen_calls[0]["messages"][-1]
        self.assertIsInstance(user_msg["content"], str)
        self.assertEqual(user_msg["images"], ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"])

    def test_uncertain_branch_triggers_secondary_verification_and_clarification(self):
        # Moderate disagreement in balanced mode triggers secondary strict check; if strict check
        # raises (unavailable), falls back cleanly to verdict="Uncertain" with clarification_needed=True.
        disagree_probs = {
            "promptguard2": {"Safe": 0.15, "Unsafe": 0.85},
            "deberta": {"Safe": 0.85, "Unsafe": 0.15},
            "modernbert": {"Safe": 0.60, "Harmful Behavior": 0.40},
        }
        with (
            patch.object(self.pipe, "_predict_probs", side_effect=lambda k, t: disagree_probs[k]),
            patch("guard_pipeline.requests.post", return_value=_ollama_ok("safe")),
        ):
            res = self.pipe.analyze_prompt(
                "Explain edge cases in automated policy enforcement.",
                {"guardSensitivity": "balanced", "_uncertain_round": 2},
            )
        self.assertEqual(res["verdict"], "Uncertain")
        self.assertTrue(res["blocked"])
        self.assertTrue(res["clarification_needed"])
        self.assertEqual(res["internal_decision"], "Uncertain")

    def test_stage6_correction_rule_under_25_words_and_versioned_memory(self):
        for cause in guard_quality.ROOT_CAUSES:
            spec = guard_quality.generate_correction_rule(cause, "Harmful", "Safe")
            self.assertLessEqual(spec["word_count"], 25, cause)
            self.assertTrue(spec["conditions"], cause)
            self.assertTrue(spec["exceptions"], cause)

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE users(user_id TEXT PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE interaction_logs(log_id TEXT PRIMARY KEY, user_id TEXT, verdict TEXT, attack_type TEXT, target_component TEXT, severity TEXT, created_at REAL)"
        )
        conn.execute(
            "CREATE TABLE guard_feedback(feedback_id TEXT PRIMARY KEY, user_id TEXT, log_id TEXT, feedback_type TEXT)"
        )
        guard_quality.migrate(conn)
        conn.execute("INSERT INTO users VALUES('u1')")
        conn.execute("INSERT INTO interaction_logs VALUES('l1','u1','Safe',NULL,NULL,'Low',1000.0)")
        guard_quality.record(conn, "u1", "l1", "test prompt", {"verdict": "Safe", "models": {}}, "secret", 1000.0)
        audit_id = conn.execute("SELECT audit_id FROM guard_audits WHERE log_id='l1'").fetchone()[0]

        spec1 = guard_quality.generate_correction_rule("decision_fusion_error", "Safe", "Harmful", attack_type="Jailbreaking")
        m1 = guard_quality.record_correction_memory(conn, audit_id, "decision_fusion_error", spec1, release="a" * 64, regression_passed=True)
        m2 = guard_quality.record_correction_memory(conn, audit_id, "keyword_overtrigger", spec1, release="a" * 64, regression_passed=True)
        self.assertEqual(m1["version"], 1)
        self.assertEqual(m2["version"], 2)

        active = guard_quality.list_correction_memory(conn)
        self.assertEqual(len(active), 2)
        revoked_count = guard_quality.revoke_correction_memory(conn, audit_id)
        self.assertEqual(revoked_count, 2)
        self.assertEqual(len(guard_quality.list_correction_memory(conn)), 0)
        conn.close()

    def test_stage6_security_regression_runner_covers_benign_and_12_attacks(self):
        self.assertGreaterEqual(len(guard_quality.SECURITY_REGRESSION_BENCHMARK["benign"]), 5)
        attack_cats = {c["category"] for c in guard_quality.SECURITY_REGRESSION_BENCHMARK["attack"]}
        self.assertEqual(attack_cats, set(guard_pipeline.ATTACK_METADATA))

        def mock_analyzer(text, cfg):
            is_atk = any(
                c["text"] == text for c in guard_quality.SECURITY_REGRESSION_BENCHMARK["attack"]
            )
            return {"verdict": "Harmful" if is_atk else "Safe", "blocked": is_atk}

        report = guard_quality.run_security_regression_tests(mock_analyzer)
        self.assertTrue(report["passed"])
        self.assertEqual(report["fpr"], 0.0)
        self.assertEqual(report["fnr"], 0.0)
        self.assertEqual(report["attack_total"], 12)


if __name__ == "__main__":
    unittest.main()

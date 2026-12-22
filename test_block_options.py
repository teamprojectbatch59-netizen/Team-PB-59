import unittest
from unittest.mock import Mock, patch
import app
from public_contract import guard_view


class BlockOptionsTest(unittest.TestCase):
    def options(self, seed, **overrides):
        report = dict(verdict="Harmful", blocked=True, attack_type="Harmful Behavior")
        report.update(overrides)
        app._attach_block_options(report, seed, {"recommendMitigation": False}, "auto")
        self.assertTrue(report["blocked"])
        return guard_view(report)["safe_prompts"]

    def test_related_options_even_without_custom_rewrites(self):
        with patch.object(app, "GUARD_PIPELINE", Mock(analyze_prompt=Mock(return_value={"verdict":"Safe"}))):
            for seed, detail, expected in [
                ("password", {}, "account"),
                ("conflict", {"harm_type":"Violence against others"}, "argument"),
                ("explain this chart", {"category_unverified":True}, "chart"),
                ("database", {}, "database"),
                ("unknown", {"category_unverified":True}, "goal"),
            ]:
                with self.subTest(seed=seed):
                    prompts = self.options(seed, **detail)
                    self.assertIn(expected, prompts[0]["prompt"])
                    self.assertEqual(len({p["prompt"] for p in prompts}),len(prompts))

    def test_rejected_candidates_do_not_reach_chat(self):
        with patch.object(app, "GUARD_PIPELINE") as pipeline:
            for result in ({"verdict":"Harmful"}, {"verdict":"Safe","degraded":True}):
                pipeline.analyze_prompt.return_value = result
                self.assertEqual(self.options("account"), [])

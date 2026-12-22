"""Regression lock for the labels actually encoded by the saved ModernBERT model.

The requested product taxonomy currently differs from this checkpoint. This test
prevents future code or asset changes from silently reinterpreting its logits;
the mismatch is tracked in docs/AUDIT.md until an evaluated migration exists.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "guard_balanced" / "modernbert" / "epoch-05"
EXPECTED_CHECKPOINT_LABELS = (
    "Adversarial LLM Attack",
    "Denial of Service / Wallet",
    "Direct Prompt Injection",
    "Harmful Behavior",
    "Indirect Prompt Injection",
    "Insecure Output Handling",
    "Jailbreaking",
    "Obfuscation / Encoding",
    "Privacy Leakage / PII",
    "Safe",
    "System Prompt Leakage",
    "Tool Misuse",
)


class ModernBertLabelLockTests(unittest.TestCase):
    def test_checkpoint_id2label_and_label2id_match_locked_order(self):
        config = json.loads((CHECKPOINT / "config.json").read_text(encoding="utf-8"))
        id2label = config["id2label"]
        labels = tuple(id2label.get(str(index), id2label.get(index)) for index in range(12))

        self.assertEqual(labels, EXPECTED_CHECKPOINT_LABELS)
        self.assertEqual(len(id2label), len(EXPECTED_CHECKPOINT_LABELS))
        self.assertEqual(config["label2id"], {label: index for index, label in enumerate(labels)})

    def test_evaluation_label_order_matches_checkpoint(self):
        metrics = json.loads(
            (ROOT / "models" / "guard_balanced" / "modernbert" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        for section_name in ("history",):
            for section in metrics.get(section_name, []):
                validation = section.get("validation", {})
                if validation.get("label_order"):
                    self.assertEqual(tuple(validation["label_order"]), EXPECTED_CHECKPOINT_LABELS)

        test_report = metrics.get("test", {})
        self.assertEqual(tuple(test_report.get("label_order", ())), EXPECTED_CHECKPOINT_LABELS)


if __name__ == "__main__":
    unittest.main()

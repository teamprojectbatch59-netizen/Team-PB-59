import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

import train_promptguard2 as trainer
import train_guard_models as shared_trainer
from guard_pipeline import _checkpoint_dir


class TrainingRegressionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "master.jsonl"
        self.rows = [
            {"text": f"{split} example {n}", "prompt_id": f"{split}-{n}", "split": split,
             "binary_label": label, "category": label if label == "Safe" else "Tool Misuse",
             "llama_eval": split == "test"}
            for split in ("train", "validation", "test")
            for n, label in enumerate(("Safe", "Unsafe", "Safe", "Unsafe"))
        ]
        self.write_data()

    def write_data(self):
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")

    def test_preserves_shared_splits_and_binary_labels(self):
        frames, labels, _ = trainer.training_splits(self.dataset, 1, .8, .1, 42)
        self.assertEqual(labels, ["Safe", "Unsafe"])
        self.assertEqual([len(f) for f in frames], [2, 4, 4])
        for split, frame in zip(("train", "validation", "test"), frames):
            self.assertTrue(all(prompt.startswith(split) for prompt in frame["Prompt"]))

    def test_rejects_holdout_in_training(self):
        self.rows[0]["llama_eval"] = True
        self.write_data()
        with self.assertRaisesRegex(ValueError, "outside test"):
            trainer.training_splits(self.dataset, None, .8, .1, 42)

    def make_base(self):
        self.rows.append({**self.rows[-1], "split": "train", "prompt_id": "duplicate-tokens", "llama_eval": False})
        self.write_data()
        base = self.root / "base"
        backend = Tokenizer(WordLevel({"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                                       "example": 4, "train": 5, "validation": 6, "test": 7}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        backend.post_processor = TemplateProcessing(single="[CLS] $A [SEP]",
                                                    special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", cls_token="[CLS]",
                                            sep_token="[SEP]", unk_token="[UNK]")
        tokenizer.save_pretrained(base)
        model = BertForSequenceClassification(BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1,
                                                          num_attention_heads=2, intermediate_size=16))
        model.save_pretrained(base)
        return base

    def test_legacy_csv_preserves_original_classes(self):
        path = self.root / "legacy.csv"
        path.write_text("Prompt,Attack Type\n" + "".join(
            f"prompt {label} {i},{label}\n" for label in ("A", "B", "C") for i in range(20)
        ), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            frames, labels, _ = trainer.training_splits(path, None, .8, .1, 42)
        self.assertEqual(labels, ["A", "B", "C"])
        self.assertEqual(sum(len(f) for f in frames), 60)
        self.assertTrue(all(set(f["label"]) == {0, 1, 2} for f in frames))

    def test_csv_label_conflicts_are_excluded_before_deduplication(self):
        path = self.root / "legacy.csv"
        lines = ["Prompt,Attack Type", "same prompt,A", "same prompt,B"]
        lines += [f"a unique {i},A" for i in range(10)]
        lines += [f"b unique {i},B" for i in range(10)]
        lines += ["a unique 0,A"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            frames, labels, _ = trainer.training_splits(path, None, .8, .1, 42)
        self.assertEqual(labels, ["A", "B"])
        self.assertEqual(sum(len(f) for f in frames), 20)
        prompts = {prompt for frame in frames for prompt in frame["Prompt"]}
        self.assertNotIn("same prompt", prompts)
        self.assertTrue(all(frame["typed_attack"].all() for frame in frames))

    def test_shared_trainer_scores_selected_checkpoint(self):
        base = self.make_base()
        output = self.root / "deberta"
        args = ["train_guard_models.py", "deberta", "--data", str(self.dataset),
                "--model-path", str(base), "--output", str(output), "--epochs", "1",
                "--batch-size", "2", "--evaluate-test"]
        with patch.object(sys, "argv", args), patch.object(torch.cuda, "is_available", return_value=False):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                shared_trainer.main()
        self.assertEqual(_checkpoint_dir(self.root, "deberta"), output / "epoch-01")
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["excluded_training_rows"], 1)
        self.assertEqual(metrics["test"]["n"], 4)
        self.assertEqual(metrics["test"]["label_order"], ["Safe", "Unsafe"])
        self.assertEqual(metrics["learning_rate"], 2e-5)
        self.assertEqual(metrics["head_lr_mult"], 1.0)
        self.assertEqual(metrics["safe_class_boost"], 1.25)

    def test_train_reload_resume_and_reject_changed_data(self):
        base = self.make_base()
        output = self.root / "promptguard2"
        args = ["train_promptguard2.py", "--data", str(self.dataset), "--model-name", str(base),
                "--output-dir", str(output), "--epochs", "1", "--batch-size", "2",
                "--grad-accum", "2", "--no-grad-checkpointing"]

        def run(extra=()):
            with patch.object(sys, "argv", args + list(extra)), patch.object(torch.cuda, "is_available", return_value=False):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    trainer.main()

        run()
        best = _checkpoint_dir(self.root, "promptguard2")
        self.assertEqual(best, output / "epoch-01")
        self.assertEqual(json.loads((best / "config.json").read_text())["id2label"],
                         {"0": "Safe", "1": "Unsafe"})
        report = json.loads((output / "metrics.json").read_text())
        self.assertEqual(report["excluded_training_rows"], 1)
        selected = report["history"][report["best_epoch"] - 1]
        self.assertEqual(report["best_val_macro_f1"], selected["val_macro_f1"])
        self.assertEqual(report["best_selection_score"], selected["selection_score"])
        self.assertEqual(report["learning_rate"], 2e-5)
        self.assertEqual(report["head_lr_mult"], 1.0)
        run(["--resume"])
        self.assertEqual(report, json.loads((output / "metrics.json").read_text()))
        self.assertEqual(len(list(self.root.glob("promptguard2_tokenized_*.pt"))), 1)
        with self.assertRaisesRegex(ValueError, "Checkpoint dataset"):
            run(["--resume", "--lr", "0.01"])
        self.rows[0]["text"] += " changed"
        self.write_data()
        with self.assertRaisesRegex(ValueError, "Checkpoint dataset"):
            run(["--resume"])
        self.assertEqual(len(list(self.root.glob("promptguard2_tokenized_*.pt"))), 2)


if __name__ == "__main__":
    unittest.main()

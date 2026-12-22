"""Evaluate a validation-selected Safe logit bias against the trained ModernBERT checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from guard_pipeline import _REPORT_SECTION_NUMBER_RE, GuardPipeline, prepare_classifier_input
from train_guard_models import build_epoch_batches, collate_batch, encode, read_view


@torch.inference_mode()
def predict(model, tokenizer, rows, label_ids, length, batch_size, device, split, *, models_dir: Path | None = None, windowed: bool = True, pipe: GuardPipeline | None = None):
    if windowed and models_dir is not None:
        if pipe is None:
            pipe = GuardPipeline(models_dir)
        # Inject the exact checkpoint loaded from --run so non-default run folders are evaluated accurately without double-loading VRAM.
        pipe._loaded["modernbert"] = (tokenizer, model)
        id2label = model.config.id2label
        ordered_labels = [id2label.get(i, id2label.get(str(i))) for i in range(len(label_ids))]
        probs = np.empty((len(rows), len(ordered_labels)), dtype=np.float32)
        for i, row in enumerate(rows):
            prep, cleaned = prepare_classifier_input(row[0], {"nlpPreprocessing": True, "stripHtmlTags": True})
            model_text = cleaned if prep["had_invisible_chars"] else _REPORT_SECTION_NUMBER_RE.sub("", cleaned)
            dist = pipe._predict_probs("modernbert", model_text, max_length=length)
            if not dist:
                raise RuntimeError(f"Missing ModernBERT prediction at row {i}")
            probs[i] = [float(dist[lbl]) for lbl in ordered_labels]
        targets = np.array([label_ids[r[1]] for r in rows], dtype=np.int64)
        probs_f64 = np.clip(probs.astype(np.float64), 1e-12, 1.0)
        return np.log(probs_f64), targets

    data = encode(rows, tokenizer, label_ids, length, split)
    logits = np.empty((len(rows), len(label_ids)), dtype=np.float32)
    for indices in build_epoch_batches(data, batch_size, shuffle=False, seed=0):
        ids, mask, _ = collate_batch(data, indices, tokenizer.pad_token_id, device)
        output = model(input_ids=ids, attention_mask=mask)
        logits[indices] = output.logits.float().cpu().numpy()
    return logits, data["labels"]


def measure(logits, labels, safe, bias):
    adjusted = logits.copy()
    adjusted[:, safe] += bias
    predictions = adjusted.argmax(axis=1)
    fp = int(((predictions != safe) & (labels == safe)).sum())
    misses = int(((predictions == safe) & (labels != safe)).sum())
    safe_count = int((labels == safe).sum())
    attack_count = len(labels) - safe_count
    return dict(safe_examples=safe_count, attack_examples=attack_count,
                false_positives=fp, missed_attacks=misses,
                false_positive_rate=(fp / safe_count) if safe_count else None,
                attack_recall=(1 - misses / attack_count) if attack_count else None,
                correct_classifications=int((predictions == labels).sum()))


def select(logits, labels, safe):
    best_bias = 0.
    baseline = best = measure(logits, labels, safe, 0.)
    # Prefer the smallest change in the event of ties. Set a fixed grid in advance.
    for bias in (0.05, 0.1, 0.25, 0.5, 1., 1.5, 2., 3.):
        metrics = measure(logits, labels, safe, bias)
        if metrics["missed_attacks"] == baseline["missed_attacks"] and metrics["false_positives"] < best["false_positives"]:
            best_bias, best = bias, metrics
    return best_bias, baseline, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("models/guard_balanced/modernbert"))
    parser.add_argument("--data", type=Path, default=Path("data/guard_balanced/master.jsonl"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--truncate-only", action="store_true", help="Evaluate truncated raw text instead of production windowed inference")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.report and args.report.exists():
        parser.error("Choose a new report path")
    run = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    ckpt = args.run / run["best_checkpoint"]
    rows, labels, _, digest = read_view(args.data, multiclass=True, strict=run["strict"])
    if digest != run["dataset_sha256"]:
        parser.error("Dataset fingerprint differs from the checkpoint's training run")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, local_files_only=True).float().to(device).eval()  # nosec B615 - reads only a local checkpoint.
    tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
    label_ids = model.config.label2id
    if set(labels) != set(label_ids):
        parser.error("Dataset labels differ from checkpoint labels")
    safe = label_ids["Safe"]
    shared_pipe = GuardPipeline(args.run.parent) if not args.truncate_only else None
    def score(split):
        return predict(
            model, tokenizer, rows[split], label_ids, run["max_length"],
            args.batch_size, device, split,
            models_dir=args.run.parent, windowed=not args.truncate_only, pipe=shared_pipe,
        )

    logits, targets = score("validation")
    bias, base_val, selected_val = select(logits, targets, safe)
    print(f"Validation selected Safe bias {bias:g}", flush=True)
    logits, targets = score("test")
    report = dict(checkpoint=ckpt.name, dataset_sha256=digest, max_length=run["max_length"],
                  device=str(device), safe_logit_bias=bias,
                  selection="Minimize validation false positives with zero additional validation misses.",
                  validation={"baseline": base_val, "selected": selected_val},
                  test={"baseline": measure(logits, targets, safe, 0.),
                        "selected": measure(logits, targets, safe, bias)})
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")


if __name__ == "__main__":
    main()

"""Fine-tune local guard classifiers on the prepared, shared train/validation/test split."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from guard_training_data import DEFAULT_LEARNING_RATES, exclude_heldout_tokens, isolate_validation, read_view
from train_promptguard2 import build_epoch_batches, collate_batch, set_seed, tokenize_split


MODELS = {
    "promptguard2": "meta-llama/Llama-Prompt-Guard-2-86M",
    "deberta": "microsoft/deberta-v3-small",
    "modernbert": "answerdotai/ModernBERT-base",
}


def encode(rows, tokenizer, label_ids, length, split):
    texts = [row[0] for row in rows]
    targets = np.array([label_ids[row[1]] for row in rows])
    return tokenize_split(tokenizer, texts, targets, length, split, chunk_size=512)


@torch.inference_mode()
def evaluate(model, encoded, rows, labels, class_risk, tokenizer, device, batch_size, return_outputs=False):
    model.eval()
    targets = encoded["labels"]
    predicted = np.empty_like(targets)
    probs = np.empty((len(targets), len(labels)), dtype=np.float32) if return_outputs else None
    use_amp = device.type == "cuda" and getattr(model.config, "model_type", "") != "deberta-v2"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    for indices in build_epoch_batches(encoded, batch_size, shuffle=False, seed=0):
        ids, mask, _ = collate_batch(encoded, indices, tokenizer.pad_token_id, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(input_ids=ids, attention_mask=mask).logits
        logits_f = logits.float()
        predicted[indices] = logits_f.argmax(-1).cpu().numpy()
        if probs is not None:
            probs[indices] = torch.softmax(logits_f, dim=-1).cpu().numpy()
    risk = np.array([row[2] == "Unsafe" for row in rows])
    typed_attack = np.array([row[3] for row in rows])
    alerts = np.array([class_risk[labels[index]] == "Unsafe" for index in predicted])

    def alert_rate(mask):
        return float(alerts[mask].mean()) if mask.any() else None

    label_ids = list(range(len(labels)))
    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        targets, predicted, labels=label_ids, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1_arr[i]),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }
    metrics = {
        "n": len(rows),
        "accuracy": float((targets == predicted).mean()),
        "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()),
        "macro_f1": float(f1_score(targets, predicted, average="macro", labels=label_ids, zero_division=0)),
        "attack_recall": alert_rate(typed_attack),
        "attack_support": int(typed_attack.sum()),
        "source_unsafe_recall": alert_rate(risk),
        "source_unsafe_support": int(risk.sum()),
        "false_positive_rate": alert_rate(~risk),
        "safe_support": int((~risk).sum()),
        "label_order": labels,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(targets, predicted, labels=label_ids).tolist(),
    }
    if return_outputs:
        return metrics, targets, predicted, probs
    return metrics


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--data", type=Path, default=Path("data/guard_balanced/master.jsonl"))
    parser.add_argument("--model-path", help="Alternate locally cached model ID or model directory")
    parser.add_argument("--output", type=Path, help="New model run directory")
    parser.add_argument("--strict", action="store_true", help="ModernBERT: use the equal-count subset")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the validation-selected checkpoint on the test split")
    parser.add_argument("--keep-all-epochs", action="store_true", help="Retain superseded epoch-XX checkpoint directories instead of pruning them")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Peak learning rate (Prompt Guard 2 and DeBERTa 2e-5, ModernBERT 3e-5)",
    )
    parser.add_argument(
        "--head-lr-mult",
        type=float,
        default=1.0,
        help="Classifier/pooler head learning-rate multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--safe-class-boost",
        type=float,
        default=1.25,
        help="Extra loss weight multiplier on the Safe class to reduce false positives (default: 1.25)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.learning_rate is None:
        args.learning_rate = DEFAULT_LEARNING_RATES[args.model]
    multiclass = args.model == "modernbert"
    if args.strict and not multiclass:
        parser.error("--strict applies to ModernBERT")
    if min(args.epochs, args.batch_size, args.max_length) < 1 or args.learning_rate <= 0 or args.head_lr_mult <= 0 or args.safe_class_boost <= 0:
        parser.error("epochs, batch size, max length, learning rate, head_lr_mult and safe_class_boost must be positive")
    model_id = args.model_path or MODELS[args.model]
    output = args.output or Path("models/guard_balanced") / (args.model + ("_strict" if args.strict else ""))
    if output.exists():
        parser.error(f"Choose a new directory with --output. A run already exists at {output}")

    rows, labels, class_risk, data_hash = read_view(args.data, multiclass, args.strict)
    label_ids = {label: i for i, label in enumerate(labels)}
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(  # nosec B615 - reads only a local checkpoint.
        model_id, local_files_only=True, num_labels=len(labels), label2id=label_ids,
        id2label=dict(enumerate(labels)), ignore_mismatched_sizes=True,
    )
    # Ensure master weights are FP32 (checkpoints like deberta-v3-small ship in fp16 and overflow AdamW if left in fp16).
    model = model.float()
    if args.model == "promptguard2":
        model.get_input_embeddings().requires_grad_(False)
    if model.supports_gradient_checkpointing and args.model == "promptguard2":
        model.gradient_checkpointing_enable()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train = encode(rows["train"], tokenizer, label_ids, args.max_length, "Tokenizing training")
    val = encode(rows["validation"], tokenizer, label_ids, args.max_length, "Tokenizing validation")
    test = encode(rows["test"], tokenizer, label_ids, args.max_length, "Tokenizing held-out test")
    train, removed = exclude_heldout_tokens(train, val, test)
    val, excluded_val = isolate_validation(val, test)
    rows["validation"] = [r for i, r in enumerate(rows["validation"]) if i not in excluded_val]
    counts = Counter(labels[i] for i in train["labels"])
    train_count = len(train["labels"])
    output.mkdir(parents=True, exist_ok=False)
    run = {
        "base_model": model_id, "dataset_sha256": data_hash, "model": args.model, "strict": args.strict,
        "train_class_counts": dict(counts), "seed": args.seed, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "head_lr_mult": args.head_lr_mult,
        "safe_class_boost": args.safe_class_boost, "batch_size": args.batch_size, "max_length": args.max_length,
        "excluded_training_rows": removed,
        "excluded_validation_rows": len(excluded_val),
        "pre_exclusion_tokenized_overlaps_removed": removed,
        "tokenized_overlap_counts": {"validation": 0, "test": 0},
        "selection": ["max (macro_f1 - 0.15 * false_positive_rate)", "max attack_recall", "min false_positive_rate"],
        "history": [],
    }
    raw_weights = [train_count / (len(labels) * counts[label]) for label in labels]
    # Dampen multiclass inverse-frequency weights (sqrt) so Safe isn't penalized 11x on 12-class ModernBERT,
    # and apply safe_class_boost to penalize false positives on benign prompts.
    class_weight_list = [
        ((w ** 0.5) if multiclass else w) * (args.safe_class_boost if label == "Safe" else 1.0)
        for label, w in zip(labels, raw_weights)
    ]
    weights = torch.tensor(class_weight_list, device=device, dtype=torch.float32)
    label_smoothing = 0.05
    criterion = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum", label_smoothing=label_smoothing)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    head_keys = ("classifier", "head", "pooler", "score")
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(h in n for h in head_keys) and not any(nd in n for nd in no_decay)],
            "lr": args.learning_rate, "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(h in n for h in head_keys) and any(nd in n for nd in no_decay)],
            "lr": args.learning_rate, "weight_decay": 0.0,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(h in n for h in head_keys) and not any(nd in n for nd in no_decay)],
            "lr": args.learning_rate * args.head_lr_mult, "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(h in n for h in head_keys) and any(nd in n for nd in no_decay)],
            "lr": args.learning_rate * args.head_lr_mult, "weight_decay": 0.0,
        },
    ]
    param_groups = [g for g in param_groups if g["params"]]
    optimizer = torch.optim.AdamW(param_groups, lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = max(1, (train_count + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_ratio = 0.10 if args.model in ("deberta", "modernbert") else 0.08
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(warmup_ratio * total_steps)), num_training_steps=total_steps)
    # DeBERTa-v3 disentangled attention overflows in bf16/fp16 AMP; run it in FP32 for stability and higher accuracy.
    use_amp = device.type == "cuda" and getattr(model.config, "model_type", "") != "deberta-v2" and args.model != "deberta"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = build_epoch_batches(train, args.batch_size, shuffle=True, seed=args.seed + epoch)
        total_loss = 0.0
        total_weight = 0.0
        for indices in tqdm(batches, desc=f"Epoch {epoch}/{args.epochs}", unit="batch"):
            ids, mask, targets = collate_batch(train, indices, tokenizer.pad_token_id, device)
            optimizer.zero_grad(set_to_none=True)
            batch_weight = weights[targets].sum().clamp_min(1e-12)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
                raw_loss = criterion(logits.float(), targets)
                loss = raw_loss / batch_weight
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) detected at epoch {epoch}. Aborting.")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
            total_loss += float(raw_loss.detach().item())
            total_weight += float(batch_weight.detach().item())
        train_loss = total_loss / max(1e-12, total_weight)
        metrics = evaluate(model, val, rows["validation"], labels, class_risk, tokenizer, device, max(args.batch_size * 2, 16))
        metrics["train_loss"] = train_loss
        run["history"].append({"epoch": epoch, "validation": metrics})
        # A missing group makes its metric unavailable for every checkpoint in this run.
        recall = metrics["attack_recall"]
        fpr = metrics["false_positive_rate"]
        fp_penalized_f1 = metrics["macro_f1"] - (0.15 * fpr if fpr is not None else 0.0)
        ranking = (fp_penalized_f1, recall if recall is not None else -1, -fpr if fpr is not None else -1)
        if best is None or ranking > best:
            prev_best = output / run["best_checkpoint"] if "best_checkpoint" in run else None
            checkpoint = output / f"epoch-{epoch:02d}"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            run["best_checkpoint"] = checkpoint.name
            run["best_epoch"] = epoch
            best = ranking
            save_json(output / "metrics.json", run)
            if not args.keep_all_epochs and prev_best is not None and prev_best != checkpoint and prev_best.is_dir():
                shutil.rmtree(prev_best, ignore_errors=True)
        else:
            save_json(output / "metrics.json", run)
        print(f"Epoch {epoch} validation: {json.dumps({k: v for k, v in metrics.items() if isinstance(v, (int, float))})}")
    if args.evaluate_test:
        # Release optimizer, param_groups, and model parameter references before loading the selected checkpoint.
        import gc

        del scheduler, optimizer, param_groups, model, logits, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        selected = AutoModelForSequenceClassification.from_pretrained(output / run["best_checkpoint"], local_files_only=True)  # nosec B615 - reads only a local checkpoint.
        if args.model == "deberta" or getattr(selected.config, "model_type", "") == "deberta-v2":
            selected = selected.float()
        selected.to(device)
        test_metrics, targets, predicted, probs = evaluate(
            selected, test, rows["test"], labels, class_risk, tokenizer, device, max(args.batch_size * 2, 16), return_outputs=True
        )
        run["test"] = test_metrics
        np.savez_compressed(
            output / "test_predictions.npz",
            targets=targets,
            predictions=predicted,
            probs=probs,
            labels=np.array(labels),
        )
        save_json(output / "metrics.json", run)
    print(f"Selected checkpoint: {output / run['best_checkpoint']}")


if __name__ == "__main__":
    main()


"""Fit validation-only Platt/temperature calibration and ModernBERT prior correction for GuardPipeline.

Fits all calibration parameters strictly on the validation split (never the test split) so
PromptGuard2, DeBERTa-v3, and 12-class ModernBERT produce well-calibrated log-odds before
ensemble fusion in guard_pipeline.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from guard_pipeline import (
    _REPORT_SECTION_NUMBER_RE,
    GuardPipeline,
    _checkpoint_dir,
    _checkpoint_fingerprint,
    prepare_classifier_input,
)
from train_promptguard2 import build_epoch_batches, collate_batch, tokenize_split
from prepare_guard_holdouts import signatures_for


def _fit_modernbert_safe_bias(
    probs: np.ndarray,
    safe_idx: int,
    y_val: np.ndarray,
    *,
    max_extra_misses: int | None = None,
    recall_tolerance: float = 0.002,
) -> float:
    """Choose the ModernBERT Safe logit bias in [0, ln(11)] minimizing validation FPs within a tight recall tolerance."""
    base_preds = probs.argmax(axis=1) != safe_idx
    pos_count = int((y_val == 1).sum())
    base_misses = int(((y_val == 1) & (~base_preds)).sum())
    base_fp = int(((y_val == 0) & base_preds).sum())
    allowed_extra_misses = (
        int(max(0, max_extra_misses))
        if max_extra_misses is not None
        else int(math.floor(pos_count * max(0.0, float(recall_tolerance))))
    )
    best_bias = 0.0
    best_score = 0
    for bias in np.linspace(0.0, math.log(11.0), 49):
        factor = math.exp(float(bias))
        adj = probs.copy()
        adj[:, safe_idx] *= factor
        preds = adj.argmax(axis=1) != safe_idx
        misses = int(((y_val == 1) & (~preds)).sum())
        fp = int(((y_val == 0) & preds).sum())
        extra_misses = max(0, misses - base_misses)
        if extra_misses <= allowed_extra_misses and fp < base_fp:
            # Reward FP reduction while penalizing any extra missed attacks 5x.
            score = (base_fp - fp) - 5 * extra_misses
            if score > best_score:
                best_score = score
                best_bias = float(bias)
    return round(best_bias, 6)


def _prob_to_logodds(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    for i in range(n_bins):
        upper = bins[i + 1]
        mask = (probs >= bins[i]) & (probs < upper if i < n_bins - 1 else probs <= upper)
        if mask.any():
            err += float(mask.mean()) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return float(err)


def _nll_from_logits(y_true: np.ndarray, logits: np.ndarray) -> float:
    s = logits.astype(np.float64)
    y = y_true.astype(np.float64)
    return float(np.mean(np.logaddexp(0.0, s) - y * s))


def _nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _fit_platt(z_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    def loss(params: np.ndarray) -> float:
        log_a = float(np.clip(params[0], -9.21034, 9.21034))
        a = math.exp(log_a)
        b = float(params[1])
        return _nll_from_logits(y_val, a * z_val + b)

    res = minimize(loss, np.array([0.0, 0.0], dtype=np.float64), method="Nelder-Mead")
    a = max(1e-4, math.exp(float(np.clip(res.x[0], -9.21034, 9.21034))))
    return float(a), float(res.x[1])


def _fit_threshold_for_recall_floor(
    probs: np.ndarray,
    y_val: np.ndarray,
    *,
    min_recall: float,
    lo: float,
    hi: float,
    default: float,
) -> tuple[float, float, float]:
    """Select the highest threshold in [lo, hi] (minimizing FPR) that still meets min_recall on validation."""
    pos = y_val == 1
    neg = y_val == 0
    best_th = default
    best_fp = int((probs[neg] >= default).sum())
    best_rec = float((probs[pos] >= default).mean()) if pos.any() else 1.0
    found = False
    for th in np.linspace(hi, lo, 35):
        th_f = round(float(th), 3)
        rec = float((probs[pos] >= th_f).mean()) if pos.any() else 1.0
        fp = int((probs[neg] >= th_f).sum())
        if rec >= min_recall and (not found or fp < best_fp or (fp == best_fp and th_f > best_th)):
            found = True
            best_th = th_f
            best_fp = fp
            best_rec = rec
    if not found:
        best_th = round(float(lo), 3)
        best_fp = int((probs[neg] >= best_th).sum())
        best_rec = float((probs[pos] >= best_th).mean()) if pos.any() else 1.0
        print(
            f"Warning: recall floor {min_recall:.3f} not met in [{lo:.3f}, {hi:.3f}]; "
            f"falling back to lo={best_th:.3f} (recall={best_rec:.5f}).",
            flush=True,
        )
    fpr = float(best_fp / max(1, int(neg.sum())))
    return round(best_th, 3), round(fpr, 5), round(best_rec, 5)


@torch.inference_mode()
def _infer_probs(
    ckpt: Path,
    key: str,
    texts: list[str],
    batch_size: int,
    max_length: int,
    *,
    models_dir: Path | None = None,
    windowed: bool = True,
) -> tuple[np.ndarray, list[str]]:
    if windowed and models_dir is not None:
        pipe = GuardPipeline(models_dir)
        pair = None
        tokenizer = None
        model = None
        try:
            pair = pipe._load_classifier(key)
            if pair is None:
                raise RuntimeError(f"Failed to load {key} checkpoint")
            tokenizer, model = pair
            device = next(model.parameters()).device
            id2label = model.config.id2label
            labels = [id2label.get(i, id2label.get(str(i))) for i in range(model.config.num_labels)]
            risk_index = labels.index("Safe" if key == "modernbert" else "Unsafe")
            inner_max = max_length - tokenizer.num_special_tokens_to_add(pair=False)
            if inner_max < 1:
                raise ValueError(
                    f"max_length={max_length} is too small for tokenizer special tokens "
                    f"(num_special_tokens_to_add={tokenizer.num_special_tokens_to_add(pair=False)})"
                )
            stride = max(1, inner_max * 3 // 4)
            build_special = getattr(tokenizer, "build_inputs_with_special_tokens", None)
            if not callable(build_special):
                cls_id = int(tokenizer.cls_token_id)
                sep_id = int(tokenizer.sep_token_id)
                def build_special(token_ids: list[int]) -> list[int]:
                    return [cls_id, *token_ids, sep_id]

            # Pre-expand all preprocessed prompts into windows and run batched forward passes.
            win_seqs: list[list[int]] = []
            win_owners: list[int] = []
            max_total_windows = 512 if max_length >= 64 else 4096
            for i, raw in enumerate(texts):
                prep, cleaned = prepare_classifier_input(raw, {})
                model_text = cleaned if prep["had_invisible_chars"] else _REPORT_SECTION_NUMBER_RE.sub("", cleaned)
                raw_ids = tokenizer.encode(model_text or "", add_special_tokens=False, truncation=False)
                start = 0
                count = 0
                while count < max_total_windows:
                    win_seqs.append(build_special(raw_ids[start : start + inner_max]))
                    win_owners.append(i)
                    count += 1
                    if start + inner_max >= len(raw_ids):
                        break
                    start += stride

            pad_id = 0 if tokenizer.pad_token_id is None else int(tokenizer.pad_token_id)
            order = sorted(range(len(win_seqs)), key=lambda idx: len(win_seqs[idx]))
            probs = np.zeros((len(texts), len(labels)), dtype=np.float32)
            best_risk = np.full(len(texts), -1.0, dtype=np.float32)

            for b_start in range(0, len(order), max(1, batch_size)):
                b_idxs = order[b_start : b_start + max(1, batch_size)]
                seq_len = max(len(win_seqs[j]) for j in b_idxs)
                ids = torch.full((len(b_idxs), seq_len), pad_id, dtype=torch.long)
                mask = torch.zeros_like(ids)
                for row_i, j in enumerate(b_idxs):
                    seq = win_seqs[j]
                    ids[row_i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mask[row_i, :len(seq)] = 1
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                rows_p = logits.float().softmax(dim=-1).cpu().numpy()
                for row_i, j in enumerate(b_idxs):
                    owner = win_owners[j]
                    p_row = rows_p[row_i]
                    if not np.isfinite(p_row).all():
                        raise RuntimeError(f"Non-finite probabilities from {key} checkpoint on sample {owner}")
                    risk = float(1.0 - p_row[risk_index]) if key == "modernbert" else float(p_row[risk_index])
                    if risk > best_risk[owner]:
                        best_risk[owner] = risk
                        probs[owner] = p_row

            return probs, labels
        finally:
            pipe._loaded.clear()
            del model, tokenizer, pair
            pipe.close()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)  # nosec B615 - reads only a local checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt), local_files_only=True)  # nosec B615 - reads only a local checkpoint.
    use_bf16 = (
        device.type == "cuda"
        and key in ("promptguard2", "modernbert")
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    model = model.to(dtype=torch.bfloat16) if use_bf16 else model.float()
    model.to(device).eval()

    dummy = np.zeros(len(texts), dtype=np.int64)
    encoded = tokenize_split(tokenizer, texts, dummy, max_length, f"Tokenizing {key} validation", chunk_size=2048)
    probs = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    for indices in build_epoch_batches(encoded, batch_size, shuffle=False, seed=0):
        ids, mask, _ = collate_batch(encoded, indices, tokenizer.pad_token_id, device)
        logits = model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()
        probs[indices] = softmax(logits, axis=1)

    id2label = model.config.id2label
    labels = [id2label.get(i, id2label.get(str(i))) for i in range(model.config.num_labels)]
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/guard_balanced/master.jsonl"))
    parser.add_argument("--models", type=Path, default=Path("models/guard_balanced"))
    parser.add_argument("--output", type=Path, help="Defaults to calibration.json in --models")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--truncate-only",
        action="store_true",
        help="Use truncated raw-text inference instead of production preprocessing + highest-risk windowing.",
    )
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_length < 3:
        parser.error("batch size must be positive and max length must allow content and special tokens")
    if args.output is None:
        args.output = args.models / "calibration.json"

    digest = hashlib.sha256()
    val_texts: list[str] = []
    test_rows = []
    val_y: list[int] = []
    with args.data.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] == "test":
                test_rows.append({"text": row["text"]})
            if row["split"] == "validation":
                val_texts.append(row["text"])
                val_y.append(1 if row["binary_label"] == "Unsafe" else 0)
    dataset_sha256 = digest.hexdigest()
    if not val_texts:
        parser.error("Dataset contains no validation rows to calibrate on")
    # A validation example can coincide with a held-out input after truncation.
    # All three calibration fits must use exactly the same surviving rows.
    excluded = set()
    validation_rows = [{"text": text} for text in val_texts]
    for key in ("promptguard2", "deberta", "modernbert"):
        checkpoint = _checkpoint_dir(args.models, key)
        if checkpoint is None:
            parser.error(f"Missing {key} checkpoint under {args.models}")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
        test_keys = set(signatures_for(test_rows, tokenizer, args.max_length))
        excluded.update(i for i, sig in enumerate(signatures_for(validation_rows, tokenizer, args.max_length))
                        if sig in test_keys)
    val_texts = [text for i, text in enumerate(val_texts) if i not in excluded]
    y_val = np.array([y for i, y in enumerate(val_y) if i not in excluded], dtype=np.int64)
    if len(np.unique(y_val)) != 2:
        parser.error("Isolated calibration data requires both Safe and Unsafe rows")

    checkpoints: dict[str, str] = {}
    checkpoint_fingerprints: dict[str, str] = {}
    model_cal: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    z_cal_by_key: dict[str, np.ndarray] = {}
    fitted_mb_safe_bias = 0.0

    for key in ("promptguard2", "deberta", "modernbert"):
        ckpt = _checkpoint_dir(args.models, key)
        if ckpt is None:
            parser.error(f"Missing {key} checkpoint under {args.models}")
        metrics = json.loads((args.models / key / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("dataset_sha256") != dataset_sha256:
            parser.error(f"Dataset fingerprint differs from {key} training data")
        checkpoints[key] = ckpt.name
        checkpoint_fingerprints[key] = _checkpoint_fingerprint(ckpt)

        probs, labels = _infer_probs(
            ckpt,
            key,
            val_texts,
            args.batch_size,
            args.max_length,
            models_dir=args.models,
            windowed=not args.truncate_only,
        )
        if key == "modernbert":
            safe_idx = labels.index("Safe")
            p_unsafe = 1.0 - probs[:, safe_idx]
            # Fit Safe-logit prior bias on the balanced full validation split (50/50 Safe/Unsafe)
            # rather than the 1:11 multiclass subset so production priors match balanced evaluation.
            fitted_mb_safe_bias = _fit_modernbert_safe_bias(probs, safe_idx, y_val)
        else:
            unsafe_idx = labels.index("Unsafe")
            p_unsafe = probs[:, unsafe_idx]

        z_raw = _prob_to_logodds(p_unsafe)
        a, b = _fit_platt(z_raw, y_val)
        z_cal = a * z_raw + b
        z_cal_by_key[key] = z_cal
        p_cal = expit(z_cal)
        model_cal[key] = {"scale": round(a, 6), "bias": round(b, 6), "effective_temperature": round(1.0 / max(a, 1e-6), 4)}
        diagnostics[key] = {
            "val_nll_raw": round(_nll_from_logits(y_val, z_raw), 5),
            "val_nll_calibrated": round(_nll_from_logits(y_val, z_cal), 5),
            "val_ece_raw": round(_ece(y_val, p_unsafe), 5),
            "val_ece_calibrated": round(_ece(y_val, p_cal), 5),
        }

    bin_w = {"promptguard2": 0.60, "deberta": 0.40}
    ens_w = {"promptguard2": 0.55, "deberta": 0.30, "modernbert": 0.15}
    p_bin_val = expit(bin_w["promptguard2"] * z_cal_by_key["promptguard2"] + bin_w["deberta"] * z_cal_by_key["deberta"])
    p_ens_val = expit(
        ens_w["promptguard2"] * z_cal_by_key["promptguard2"]
        + ens_w["deberta"] * z_cal_by_key["deberta"]
        + ens_w["modernbert"] * z_cal_by_key["modernbert"]
    )
    bal_bin, bal_bin_fpr, bal_bin_rec = _fit_threshold_for_recall_floor(
        p_bin_val, y_val, min_recall=0.965, lo=0.65, hi=0.80, default=0.72
    )
    bal_ens, bal_ens_fpr, bal_ens_rec = _fit_threshold_for_recall_floor(
        p_ens_val, y_val, min_recall=0.965, lo=0.70, hi=0.84, default=0.78
    )
    perm_bin, perm_bin_fpr, perm_bin_rec = _fit_threshold_for_recall_floor(
        p_bin_val, y_val, min_recall=0.945, lo=0.82, hi=0.90, default=0.85
    )
    perm_ens, perm_ens_fpr, perm_ens_rec = _fit_threshold_for_recall_floor(
        p_ens_val, y_val, min_recall=0.945, lo=0.85, hi=0.92, default=0.88
    )
    diagnostics["cascade_thresholds"] = {
        "balanced_binary": {"threshold": bal_bin, "val_fpr": bal_bin_fpr, "val_recall": bal_bin_rec},
        "balanced_ensemble": {"threshold": bal_ens, "val_fpr": bal_ens_fpr, "val_recall": bal_ens_rec},
        "permissive_binary": {"threshold": perm_bin, "val_fpr": perm_bin_fpr, "val_recall": perm_bin_rec},
        "permissive_ensemble": {"threshold": perm_ens, "val_fpr": perm_ens_fpr, "val_recall": perm_ens_rec},
    }

    artifact = {
        "version": 3,
        "fit_split": "validation",
        "windowed_production_eval": not args.truncate_only,
        "validation_examples": int(len(y_val)),
        "excluded_validation_rows": len(excluded),
        "dataset_sha256": dataset_sha256,
        "checkpoints": checkpoints,
        "checkpoint_fingerprints": checkpoint_fingerprints,
        "models": model_cal,
        "modernbert_safe_logit_bias": fitted_mb_safe_bias,
        "binary_weights": bin_w,
        "ensemble_weights": ens_w,
        "thresholds": {
            "strict": {"binary": 0.35, "ensemble": 0.38},
            "balanced": {"binary": bal_bin, "ensemble": bal_ens},
            "permissive": {"binary": perm_bin, "ensemble": perm_ens},
        },
        "validation_diagnostics": diagnostics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(f"Wrote validation-fitted calibration to {args.output}")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()

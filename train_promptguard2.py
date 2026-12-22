"""Train binary Prompt Guard on prepared JSONL splits, or a standalone classifier on legacy CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from tempfile import NamedTemporaryFile, TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import transformers
from guard_training_data import DEFAULT_LEARNING_RATES, exclude_heldout_tokens, isolate_validation, read_view
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_balance_data(
    csv_path: Path,
    samples_per_class: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str], dict[str, int], dict[int, str]]:
    print(f"\n[1/5] Loading dataset from {csv_path} ...")
    t0 = time.time()
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    if "Prompt" not in df.columns or "Attack Type" not in df.columns:
        raise ValueError(f"Expected columns 'Prompt' and 'Attack Type', found: {list(df.columns)}")

    df = df[["Prompt", "Attack Type"]].dropna()
    df["Prompt"] = df["Prompt"].astype(str).str.strip()
    df["Attack Type"] = df["Attack Type"].astype(str).str.strip()
    df = df[(df["Prompt"] != "") & (df["Attack Type"] != "")].reset_index(drop=True)
    # A normalized prompt that appears with different labels is ambiguous: exclude every
    # copy before deduplicating so the retained label is never an arbitrary first row.
    norm_prompt = df["Prompt"].str.lower().str.replace(r"\s+", " ", regex=True)
    label_conflicts = df.groupby(norm_prompt, sort=False)["Attack Type"].transform("nunique")
    conflict_rows = int((label_conflicts > 1).sum())
    if conflict_rows:
        print(f"Dropping {conflict_rows:,} rows with conflicting labels for the same normalized prompt.")
    unambiguous = label_conflicts == 1
    df = df.loc[unambiguous].reset_index(drop=True)
    norm_prompt = norm_prompt.loc[unambiguous].reset_index(drop=True)
    # Deduplicate normalized prompts before balancing/splitting so identical prompts cannot leak across splits.
    df = df.loc[~norm_prompt.duplicated(keep="first")].reset_index(drop=True)

    raw_counts = df["Attack Type"].value_counts().sort_index()
    print(f"Loaded {len(df):,} valid rows across {len(raw_counts)} classes in {time.time() - t0:.1f}s.")

    # Balance all classes to the exact same count
    min_class_count = int(raw_counts.min())
    max_class_count = int(raw_counts.max())
    target_per_class = min_class_count if samples_per_class is None else min(samples_per_class, min_class_count)

    if min_class_count != max_class_count or samples_per_class is not None:
        print(f"Balancing dataset to {target_per_class:,} samples per class ...")
        balanced_parts = []
        for label_name, group in df.groupby("Attack Type", sort=True):
            if len(group) > target_per_class:
                balanced_parts.append(group.sample(n=target_per_class, random_state=seed))
            else:
                balanced_parts.append(group)
        df = pd.concat(balanced_parts, ignore_index=True)
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    else:
        print(f"Dataset is balanced: every class has {target_per_class:,} samples ({len(df):,} total).")

    label_names = sorted(df["Attack Type"].unique().tolist())
    label2id = {name: idx for idx, name in enumerate(label_names)}
    id2label = {idx: name for idx, name in enumerate(label_names)}
    df["label"] = df["Attack Type"].map(label2id).astype(np.int64)
    df["typed_attack"] = (df["Attack Type"] != "Safe").astype(bool)

    return df, label_names, label2id, id2label


def stratified_split(
    df: pd.DataFrame,
    label_names: list[str],
    train_frac: float,
    val_frac: float,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_frac = 1.0 - train_frac - val_frac
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0) or test_frac <= 0.0:
        raise ValueError(
            f"Invalid split fractions: train={train_frac}, val={val_frac} (test would be {test_frac})"
        )

    print(
        f"\n[2/5] Performing stratified {train_frac:.0%} / {val_frac:.0%} / {test_frac:.0%} split "
        f"(Train {train_frac:.0%}, Val {val_frac:.0%}, Test {test_frac:.0%}) ..."
    )
    train_df, temp_df = train_test_split(
        df,
        test_size=1.0 - train_frac,
        stratify=df["label"],
        random_state=seed,
    )
    val_share_of_temp = val_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1.0 - val_share_of_temp,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"  Train ({train_frac:.0%}): {len(train_df):,} rows")
    print(f"  Val   ({val_frac:.0%}): {len(val_df):,} rows")
    print(f"  Test  ({test_frac:.0%}): {len(test_df):,} rows")
    print("\nPer-class balance check (Train / Val / Test):")
    tr_c = train_df["label"].value_counts()
    va_c = val_df["label"].value_counts()
    te_c = test_df["label"].value_counts()
    for idx, name in enumerate(label_names):
        print(f"  [{idx:02d}] {name:<48} | Train: {tr_c.get(idx, 0):>6,} | Val: {va_c.get(idx, 0):>5,} | Test: {te_c.get(idx, 0):>5,}")

    return train_df, val_df, test_df


def training_splits(path, samples_per_class, train_frac, val_frac, seed):
    if path.suffix.lower() == ".jsonl":
        rows, labels, _, dataset_hash = read_view(path, multiclass=False, strict=False)
        label_ids = {name: idx for idx, name in enumerate(labels)}
        frames = []
        for name, records in rows.items():
            frame = pd.DataFrame(
                [(text, label_ids[label], bool(typed)) for text, label, _, typed in records],
                columns=["Prompt", "label", "typed_attack"],
            )
            if name == "train" and samples_per_class is not None:
                frame = pd.concat([
                    group.sample(n=min(samples_per_class, len(group)), random_state=seed)
                    for _, group in frame.groupby("label")
                ])
            frames.append(frame.reset_index(drop=True))
        return frames, labels, dataset_hash

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    frame, labels, _, _ = load_and_balance_data(path, samples_per_class, seed)
    return stratified_split(frame, labels, train_frac, val_frac, seed), labels, digest.hexdigest()


def tokenization_key(tokenizer, frames, labels, max_length):
    """Include split membership/order, class mapping, typed-attack flags and tokenizer state."""
    digest = hashlib.sha256(json.dumps([3, transformers.__version__, labels, max_length]).encode())
    with TemporaryDirectory() as folder:
        tokenizer.save_pretrained(folder)
        for file in sorted(Path(folder).iterdir()):
            if file.is_file():
                digest.update(file.name.encode())
                digest.update(file.read_bytes())
    for frame in frames:
        digest.update(len(frame).to_bytes(8, "big"))
        columns = ["Prompt", "label", *(["typed_attack"] if "typed_attack" in frame.columns else [])]
        rows = pd.util.hash_pandas_object(frame[columns], index=False)
        digest.update(rows.to_numpy().tobytes())
    return digest.hexdigest()


def save_torch_atomic(value, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        tmp = Path(temporary.name)
    try:
        torch.save(value, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def validate_resume(saved_identity, run_identity):
    if saved_identity != run_identity:
        raise ValueError("Checkpoint dataset, tokenizer, labels or training settings differ, "
                         "or the checkpoint predates run fingerprints. Use a new output directory.")


def tokenize_split(
    tokenizer,
    prompts: list[str],
    labels: np.ndarray,
    max_length: int,
    desc: str,
    chunk_size: int = 25_000,
    typed_attack: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Tokenize prompts into compact flat CSR-style arrays (flat_ids + offsets + lengths + labels)."""
    flat_chunks: list[np.ndarray] = []
    lengths_list: list[np.ndarray] = []
    typed = (
        np.zeros(len(labels), dtype=bool)
        if typed_attack is None
        else np.asarray(typed_attack, dtype=bool)
    )
    if len(typed) != len(labels):
        raise ValueError("typed_attack must align with labels")

    for start in tqdm(range(0, len(prompts), chunk_size), desc=desc, unit="chunk"):
        batch_texts = prompts[start : start + chunk_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        ids_list = enc["input_ids"]
        lens = np.fromiter((len(x) for x in ids_list), dtype=np.int32, count=len(ids_list))
        lengths_list.append(lens)
        flat = np.fromiter(
            (tok_id for seq in ids_list for tok_id in seq),
            dtype=np.int32,
            count=int(lens.sum()),
        )
        flat_chunks.append(flat)

    if not prompts:
        return {
            "flat_ids": np.empty(0, dtype=np.int32),
            "offsets": np.zeros(1, dtype=np.int64),
            "lengths": np.empty(0, dtype=np.int32),
            "labels": labels.astype(np.int64),
            "typed_attack": typed,
        }

    all_lengths = np.concatenate(lengths_list)
    offsets = np.zeros(len(all_lengths) + 1, dtype=np.int64)
    np.cumsum(all_lengths, out=offsets[1:])
    flat_ids = np.concatenate(flat_chunks)

    return {
        "flat_ids": flat_ids,
        "offsets": offsets,
        "lengths": all_lengths,
        "labels": labels.astype(np.int64),
        "typed_attack": typed,
    }


def build_epoch_batches(
    split_data: dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    seed: int,
    megabatch_multiplier: int = 50,
) -> list[np.ndarray]:
    """
    Create length-bucketed mini-batches so samples of similar token length are grouped together.
    This eliminates 60%+ wasted padding tokens while preserving SGD stochasticity.
    """
    n = len(split_data["labels"])
    indices = np.arange(n, dtype=np.int64)
    lengths = split_data["lengths"]

    if not shuffle:
        # Sort entirely by length for fastest validation/test inference
        order = indices[np.argsort(lengths)]
        return [order[i : i + batch_size] for i in range(0, n, batch_size)]

    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    mega_size = batch_size * megabatch_multiplier
    batches: list[np.ndarray] = []
    for start in range(0, n, mega_size):
        pool = indices[start : start + mega_size]
        pool_sorted = pool[np.argsort(lengths[pool], kind="mergesort")]
        for b_start in range(0, len(pool_sorted), batch_size):
            batches.append(pool_sorted[b_start : b_start + batch_size])

    rng.shuffle(batches)
    return batches


def collate_batch(
    split_data: dict[str, np.ndarray],
    batch_indices: np.ndarray,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat_ids = split_data["flat_ids"]
    offsets = split_data["offsets"]
    lengths = split_data["lengths"]
    labels = split_data["labels"]

    bsz = len(batch_indices)
    batch_lens = lengths[batch_indices]
    max_len = int(batch_lens.max())
    pad_id = 0 if pad_token_id is None else int(pad_token_id)

    input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((bsz, max_len), dtype=np.int64)

    for row_idx, sample_idx in enumerate(batch_indices):
        s = int(offsets[sample_idx])
        e = int(offsets[sample_idx + 1])
        seq_len = e - s
        input_ids[row_idx, :seq_len] = flat_ids[s:e]
        attention_mask[row_idx, :seq_len] = 1

    x = torch.from_numpy(input_ids).to(device, non_blocking=True)
    m = torch.from_numpy(attention_mask).to(device, non_blocking=True)
    y = torch.from_numpy(labels[batch_indices]).to(device, non_blocking=True)
    return x, m, y


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    split_data: dict[str, np.ndarray],
    batch_size: int,
    pad_token_id: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    criterion: nn.Module,
    desc: str = "Evaluating",
    safe_id: int | None = None,
) -> dict:
    model.eval()
    batches = build_epoch_batches(split_data, batch_size=batch_size, shuffle=False, seed=0)

    total_loss = 0.0
    total_weight = 0.0
    all_preds = np.empty(len(split_data["labels"]), dtype=np.int64)
    all_targets = np.empty(len(split_data["labels"]), dtype=np.int64)
    all_probs = None
    crit_weight = getattr(criterion, "weight", None)
    crit_reduction = getattr(criterion, "reduction", "mean")

    for batch_indices in tqdm(batches, desc=desc, leave=False, unit="batch", mininterval=5.0):
        x, m, y = collate_batch(split_data, batch_indices, pad_token_id, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            outputs = model(input_ids=x, attention_mask=m)
            logits = outputs.logits
            loss = criterion(logits, y)

        bsz = len(batch_indices)
        batch_weight = float(crit_weight[y].sum().item()) if crit_weight is not None else float(bsz)
        if crit_reduction == "sum":
            total_loss += float(loss.item())
        else:
            total_loss += float(loss.item()) * batch_weight
        total_weight += batch_weight

        batch_probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        if all_probs is None:
            all_probs = np.empty((len(split_data["labels"]), batch_probs.shape[-1]), dtype=np.float32)
        all_probs[batch_indices] = batch_probs
        preds = np.argmax(batch_probs, axis=-1)
        all_preds[batch_indices] = preds
        all_targets[batch_indices] = y.cpu().numpy()

    if all_probs is None:
        all_probs = np.empty((0, 0), dtype=np.float32)

    avg_loss = total_loss / max(1e-12, total_weight)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )

    attack_recall = None
    attack_support = 0
    false_positive_rate = None
    safe_support = 0
    if safe_id is not None:
        alerts = all_preds != safe_id
        safe_mask = all_targets == safe_id
        safe_support = int(safe_mask.sum())
        if safe_support:
            false_positive_rate = float(alerts[safe_mask].mean())
        typed = split_data.get("typed_attack")
        if typed is not None:
            typed_mask = np.asarray(typed, dtype=bool)
            attack_support = int(typed_mask.sum())
            if attack_support:
                attack_recall = float(alerts[typed_mask].mean())

    return {
        "n": int(len(all_targets)),
        "loss": avg_loss,
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "attack_recall": attack_recall,
        "attack_support": attack_support,
        "false_positive_rate": false_positive_rate,
        "safe_support": safe_support,
        "preds": all_preds,
        "targets": all_targets,
        "probs": all_probs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default="data/guard_balanced/master.jsonl", help="Prepared JSONL or legacy labeled CSV")
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-Prompt-Guard-2-86M", help="Base model ID or path")
    parser.add_argument("--model-revision", type=str, help="Immutable 40-character Hugging Face commit required if the base model must be downloaded")
    parser.add_argument("--output-dir", type=str, help="New run directory, or an existing matching run with --resume")
    parser.add_argument("--train-frac", type=float, default=0.80, help="CSV training fraction (default: 0.80)")
    parser.add_argument("--val-frac", type=float, default=0.10, help="CSV validation fraction (default: 0.10)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs (default: 5)")
    parser.add_argument("--batch-size", type=int, default=64, help="Per-step GPU micro-batch size (default: 64 with grad checkpointing)")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1 -> effective batch size 64)")
    parser.add_argument("--max-length", type=int, default=256, help="Max token sequence length (default: 256)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATES["promptguard2"], help="Peak learning rate (default: 2e-5)")
    parser.add_argument("--head-lr-mult", type=float, default=1.0, help="Classifier/pooler head learning-rate multiplier (default: 1.0)")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="CrossEntropy label smoothing (default: 0.05)")
    parser.add_argument("--safe-class-boost", type=float, default=1.25, help="Extra loss weight multiplier on the Safe class to reduce false positives (default: 1.25)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--warmup-ratio", type=float, default=0.08, help="Linear warmup ratio (default: 0.08)")
    parser.add_argument("--no-grad-checkpointing", action="store_true", help="Disable gradient checkpointing (requires more VRAM)")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Cap training examples per class for JSONL, or all examples per class before splitting CSV")
    parser.add_argument("--train-embeddings", action="store_true", help="Also unfreeze 251k vocab embedding table (requires >8 GB VRAM)")
    parser.add_argument("--resume", action="store_true", help="Resume from latest epoch checkpoint in output-dir")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"Using GPU: {gpu_name} (Free VRAM: {free_b / 1e9:.2f} GB / Total: {total_b / 1e9:.2f} GB)")
        use_amp = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = torch.device("cpu")
        print("WARNING: CUDA not available, training on CPU.")
        use_amp = False
        amp_dtype = torch.float32

    csv_path = Path(args.data).resolve()
    if not csv_path.is_file():
        parser.error(f"Dataset file not found: {csv_path}")
    if min(args.epochs, args.batch_size, args.grad_accum, args.max_length) < 1:
        parser.error("epochs, batch size, gradient accumulation and max length must be positive")
    if args.samples_per_class is not None and args.samples_per_class < 1:
        parser.error("--samples-per-class must be positive")
    if args.model_revision and not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        parser.error("--model-revision must be an immutable 40-character commit hash")
    prepared = csv_path.suffix.lower() == ".jsonl"
    default_output = "models/guard_balanced/promptguard2" if prepared else "models/promptguard2_classifier"
    output_dir = Path(args.output_dir or default_output).resolve()
    ckpt_state_path = output_dir / "checkpoint_latest.pt"
    if args.resume and not ckpt_state_path.is_file():
        parser.error(f"Cannot resume: missing {ckpt_state_path}")
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Run directory already contains files. Choose a new --output-dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    frames, label_names, data_hash = training_splits(
        csv_path, args.samples_per_class, args.train_frac, args.val_frac, args.seed
    )
    train_df, val_df, test_df = frames
    num_labels = len(label_names)
    id2label = dict(enumerate(label_names))
    label2id = {name: idx for idx, name in id2label.items()}
    # 3. Load tokenizer & pre-tokenize (with on-disk cache for fast restarts)
    print(f"\n[3/5] Loading tokenizer ({args.model_name}) ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
    except OSError as local_error:
        if not args.model_revision:
            parser.error("The base model is not cached locally. Supply --model-revision with its immutable 40-character commit before downloading.")
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.model_revision)  # nosec B615 - model_revision is validated as a 40-character commit hash.
        except OSError:
            raise local_error

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cache_tag = tokenization_key(tokenizer, frames, label_names, args.max_length)
    cache_path = csv_path.parent / f"promptguard2_tokenized_{cache_tag}.pt"

    if cache_path.is_file():
        print(f"Loading pre-tokenized splits from cache: {cache_path} ...")
        tensors = torch.load(cache_path, weights_only=True, map_location="cpu")
        cached = {name: {k: v.numpy() for k, v in split.items()} for name, split in tensors.items()}
        train_data = cached["train"]
        val_data = cached["val"]
        test_data = cached["test"]
    else:
        print(f"Tokenizing Train / Val / Test splits (max_length={args.max_length}) ...")
        train_data = tokenize_split(
            tokenizer,
            train_df["Prompt"].tolist(),
            train_df["label"].to_numpy(),
            max_length=args.max_length,
            desc="Tokenizing training split",
            typed_attack=train_df["typed_attack"].to_numpy(dtype=bool),
        )
        val_data = tokenize_split(
            tokenizer,
            val_df["Prompt"].tolist(),
            val_df["label"].to_numpy(),
            max_length=args.max_length,
            desc="Tokenizing validation split",
            typed_attack=val_df["typed_attack"].to_numpy(dtype=bool),
        )
        test_data = tokenize_split(
            tokenizer,
            test_df["Prompt"].tolist(),
            test_df["label"].to_numpy(),
            max_length=args.max_length,
            desc="Tokenizing test split",
            typed_attack=test_df["typed_attack"].to_numpy(dtype=bool),
        )
        try:
            splits = {"train": train_data, "val": val_data, "test": test_data}
            save_torch_atomic({name: {k: torch.from_numpy(v) for k, v in split.items()}
                               for name, split in splits.items()}, cache_path)
            print(f"Saved tokenized cache to {cache_path}")
        except OSError:
            pass

    train_data, excluded_rows = exclude_heldout_tokens(train_data, val_data, test_data)
    val_data, excluded_val = isolate_validation(val_data, test_data)
    split_counts = {name: len(split["labels"]) for name, split in
                    (("train", train_data), ("val", val_data), ("test", test_data))}
    total_rows = sum(split_counts.values())
    split_fractions = {name: count / total_rows for name, count in split_counts.items()}
    # Compute balanced class weights for CrossEntropyLoss with optional Safe-class boost to reduce false positives.
    class_weights_np = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_labels),
        y=train_data["labels"],
    ).astype(np.float32)
    if "Safe" in label2id and args.safe_class_boost > 0:
        class_weights_np[label2id["Safe"]] *= float(args.safe_class_boost)
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing, reduction="sum")
    eval_criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")

    # Free raw DataFrames to save system RAM
    del frames, train_df, val_df, test_df

    # 4. Load PromptGuard 2 model
    print(f"\n[4/5] Initializing {args.model_name} with {num_labels} output classes ...")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(  # nosec B615 - reads only a local checkpoint.
            args.model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        )
    except OSError as local_error:
        if not args.model_revision:
            parser.error("The base model is not cached locally. Supply --model-revision with its immutable 40-character commit before downloading.")
        try:
            model = AutoModelForSequenceClassification.from_pretrained(  # nosec B615 - model_revision is validated as a 40-character commit hash.
                args.model_name,
                revision=args.model_revision,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
        except OSError:
            raise local_error

    # Ensure FP32 master weights to avoid fp16 AdamW / DeBERTa-v2 overflow
    model = model.float()
    if model.config.model_type == "deberta-v2":
        use_amp = False
    if not args.train_embeddings and hasattr(model, "deberta") and hasattr(model.deberta, "embeddings"):
        # Freeze 251k multilingual word_embeddings table (193M params) so the 86M transformer backbone
        # trains at full GPU speed within 6 GB physical VRAM without PCIe memory thrashing.
        model.deberta.embeddings.word_embeddings.weight.requires_grad = False

    if not args.no_grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled (keeps peak VRAM < 3 GB at batch_size=64).")

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    print(f"Total parameters: {total_params:,} | Trainable backbone + head parameters: {trainable_count:,}")

    # Differential LR (higher for freshly initialized classifier/pooler) and no weight decay on bias/LayerNorm
    no_decay_keys = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    head_keys = ("classifier", "pooler")
    backbone_decay, backbone_no_decay, head_decay, head_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(k in name for k in no_decay_keys)
        is_head = any(k in name for k in head_keys)
        if is_head and not is_no_decay:
            head_decay.append(param)
        elif is_head and is_no_decay:
            head_no_decay.append(param)
        elif not is_no_decay:
            backbone_decay.append(param)
        else:
            backbone_no_decay.append(param)

    head_lr = args.lr * args.head_lr_mult
    param_groups = [
        {"params": backbone_decay, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": backbone_no_decay, "lr": args.lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": args.weight_decay},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if g["params"]]

    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=use_fused,
    )

    batches_per_epoch = math.ceil(len(train_data["labels"]) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_opt_steps * args.warmup_ratio)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 1
    best_selection_score = -1.0
    best_ranking: tuple[float, float, float] | None = None
    best_epoch = 0
    history: list[dict] = []
    best_checkpoint = "."
    run_identity = {
        "dataset_sha256": data_hash, "tokenization_key": cache_tag,
        "model_config": model.config.to_json_string(), "labels": label_names,
        "settings": {k: v for k, v in vars(args).items() if k not in {"resume", "output_dir", "data"}},
        "amp": str(amp_dtype) if use_amp else None,
    }

    if excluded_rows:
        run_identity["excluded_training_rows"] = excluded_rows
    if excluded_val:
        run_identity["excluded_validation_rows"] = len(excluded_val)

    if args.resume:
        print(f"Resuming from checkpoint: {ckpt_state_path}")
        ckpt = torch.load(ckpt_state_path, map_location="cpu", weights_only=True)
        validate_resume(ckpt.get("run_identity"), run_identity)
        best_checkpoint = ckpt["best_checkpoint"]
        if not (output_dir / best_checkpoint / "config.json").is_file():
            raise ValueError(f"Missing selected checkpoint: {output_dir / best_checkpoint}")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler.is_enabled() and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_selection_score = float(ckpt["best_val_f1"])
        history = ckpt["history"]
        if "best_epoch" in ckpt:
            best_epoch = int(ckpt["best_epoch"])
        elif prepared:
            best_epoch = int(Path(best_checkpoint).name.split("-")[-1])
        else:
            best_epoch = max(history, key=lambda h: h.get("selection_score", h["val_macro_f1"]))["epoch"]
        saved_ranking = ckpt.get("best_ranking")
        if saved_ranking is not None:
            best_ranking = tuple(float(value) for value in saved_ranking)
        elif history:
            record = history[best_epoch - 1] if 0 < best_epoch <= len(history) else max(
                history, key=lambda h: h.get("selection_score", h["val_macro_f1"])
            )
            best_ranking = (
                float(record.get("selection_score", record["val_macro_f1"])),
                float(record["attack_recall"]) if record.get("attack_recall") is not None else -1.0,
                -float(record["false_positive_rate"]) if record.get("false_positive_rate") is not None else -1.0,
            )
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and "cuda_rng" in ckpt:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device=device)
        del ckpt
        print(f"Resumed at epoch {start_epoch}/{args.epochs} (best selection score={best_selection_score:.4f})")

    # Save label mapping upfront
    with open(output_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, f, indent=2)

    print(
        f"\n[5/5] Starting training for {args.epochs} epochs "
        f"(micro_batch={args.batch_size}, grad_accum={args.grad_accum}, effective_batch={args.batch_size * args.grad_accum}, "
        f"steps/epoch={steps_per_epoch:,}, total_steps={total_opt_steps:,}) ..."
    )

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        epoch_batches = build_epoch_batches(
            train_data,
            batch_size=args.batch_size,
            shuffle=True,
            seed=args.seed + epoch,
        )

        # Accumulate metrics on the GPU to avoid a host synchronization on every step
        running_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        running_weight_t = torch.zeros((), dtype=torch.float32, device=device)
        running_correct_t = torch.zeros((), dtype=torch.int64, device=device)
        all_finite_t = torch.ones((), dtype=torch.bool, device=device)
        running_samples = 0

        pbar = tqdm(
            epoch_batches,
            desc=f"Epoch {epoch}/{args.epochs} [Train]",
            unit="batch",
            mininterval=5.0,
        )
        for step_idx, batch_indices in enumerate(pbar, start=1):
            x, m, y = collate_batch(train_data, batch_indices, pad_token_id, device)
            if (step_idx - 1) % args.grad_accum == 0:
                start = step_idx - 1
                window_batches = epoch_batches[start:start + args.grad_accum]
                window_indices = np.concatenate(window_batches) if window_batches else np.empty(0, dtype=np.int64)
                window_labels = torch.as_tensor(train_data["labels"][window_indices], dtype=torch.long, device=device)
                update_weight = class_weights[window_labels].sum().clamp_min(1e-12)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(input_ids=x, attention_mask=m)
                logits = outputs.logits
                raw_loss = criterion(logits, y)
                loss = raw_loss / update_weight

            all_finite_t &= torch.isfinite(raw_loss.detach())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            bsz = len(batch_indices)
            running_loss_t += raw_loss.detach()
            running_weight_t += class_weights[y].sum().detach()
            preds = torch.argmax(logits.detach(), dim=-1)
            running_correct_t += (preds == y).sum()
            running_samples += bsz

            is_update_step = (step_idx % args.grad_accum == 0) or (step_idx == len(epoch_batches))
            if is_update_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % 50 == 0 or step_idx == len(epoch_batches):
                if not bool(all_finite_t.item()):
                    raise RuntimeError(f"Non-finite training loss in epoch {epoch}")
                elapsed = max(1e-3, time.time() - epoch_t0)
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                pbar.set_postfix(
                    loss=f"{float(running_loss_t.item()) / max(float(running_weight_t.item()), 1e-12):.4f}",
                    acc=f"{int(running_correct_t.item()) / running_samples * 100:.2f}%",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    ips=f"{running_samples / elapsed:.0f}/s",
                    vram=f"{vram_gb:.1f}G",
                )

        train_loss = float(running_loss_t.item()) / max(float(running_weight_t.item()), 1e-12)
        train_acc = int(running_correct_t.item()) / max(1, running_samples)

        val_metrics = evaluate_split(
            model=model,
            split_data=val_data,
            batch_size=min(128, args.batch_size * 2),
            pad_token_id=pad_token_id,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            criterion=eval_criterion,
            desc=f"Epoch {epoch}/{args.epochs} [Val  ]",
            safe_id=label2id.get("Safe"),
        )
        epoch_sec = time.time() - epoch_t0

        val_fpr = val_metrics["false_positive_rate"]
        val_attack_recall = val_metrics["attack_recall"]
        val_selection_score = val_metrics["macro_f1"] - (0.15 * val_fpr if val_fpr is not None else 0.0)
        val_ranking = (
            val_selection_score,
            val_attack_recall if val_attack_recall is not None else -1.0,
            -val_fpr if val_fpr is not None else -1.0,
        )

        epoch_record = {
            "epoch": epoch,
            "n": val_metrics.get("n"),
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "val_macro_precision": round(val_metrics["macro_precision"], 5),
            "val_macro_recall": round(val_metrics["macro_recall"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "val_weighted_f1": round(val_metrics["weighted_f1"], 5),
            "attack_recall": round(val_attack_recall, 5) if val_attack_recall is not None else None,
            "false_positive_rate": round(val_fpr, 5) if val_fpr is not None else None,
            "selection_score": round(val_selection_score, 5),
            "seconds": round(epoch_sec, 1),
        }
        history.append(epoch_record)

        print(
            f"\n==> Epoch {epoch}/{args.epochs} ({epoch_sec / 60:.1f} min) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy'] * 100:.2f}% "
            f"P: {val_metrics['macro_precision'] * 100:.2f}% R: {val_metrics['macro_recall'] * 100:.2f}% "
            f"Macro-F1: {val_metrics['macro_f1'] * 100:.2f}%",
            flush=True,
        )

        # Save best model checkpoint using the documented tuple ranking
        # (FP-penalized Macro-F1, typed-attack recall, lower FPR), matching train_guard_models.py.
        if best_ranking is None or val_ranking > best_ranking:
            best_ranking = val_ranking
            best_selection_score = val_selection_score
            best_epoch = epoch
            best_checkpoint = f"epoch-{epoch:02d}" if prepared else "."
            model.save_pretrained(output_dir / best_checkpoint)
            tokenizer.save_pretrained(output_dir / best_checkpoint)
            print(f"    [✓] Saved new best model to {output_dir} (Selection Score: {best_selection_score * 100:.2f}%)", flush=True)

        # Save resumable checkpoint
        ckpt_payload = {
            "epoch": epoch,
            "best_val_f1": best_selection_score,
            "best_ranking": list(best_ranking) if best_ranking is not None else None,
            "best_epoch": best_epoch,
            "history": history,
            "best_checkpoint": best_checkpoint,
            "run_identity": run_identity,
            "torch_rng": torch.get_rng_state(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if scaler.is_enabled():
            ckpt_payload["scaler_state_dict"] = scaler.state_dict()
        if device.type == "cuda":
            ckpt_payload["cuda_rng"] = torch.cuda.get_rng_state(device)
        save_torch_atomic(ckpt_payload, ckpt_state_path)
        del ckpt_payload

        # Atomically persist per-epoch metrics so interrupted runs preserve progress.
        epoch_metrics_payload = {
            "base_model": args.model_name,
            "num_classes": num_labels,
            "split_ratios": split_fractions,
            "dataset_sha256": data_hash,
            "best_checkpoint": best_checkpoint,
            "split_counts": split_counts,
            "excluded_training_rows": excluded_rows,
            "excluded_validation_rows": len(excluded_val),
            "pre_exclusion_tokenized_overlaps_removed": excluded_rows,
            "tokenized_overlap_counts": {"validation": 0, "test": 0},
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "max_length": args.max_length,
            "learning_rate": args.lr,
            "head_lr_mult": args.head_lr_mult,
            "label_smoothing": args.label_smoothing,
            "safe_class_boost": args.safe_class_boost,
            "grad_checkpointing": not args.no_grad_checkpointing,
            "selection": ["max (macro_f1 - 0.15 * false_positive_rate)", "max attack_recall", "min false_positive_rate"],
            "best_epoch": best_epoch,
            "best_selection_score": round(best_selection_score, 5),
            "best_val_macro_f1": history[best_epoch - 1]["val_macro_f1"] if best_epoch > 0 else None,
            "history": history,
        }
        epoch_metrics_tmp = output_dir / "metrics.json.tmp"
        with epoch_metrics_tmp.open("w", encoding="utf-8") as f:
            json.dump(epoch_metrics_payload, f, indent=2)
        epoch_metrics_tmp.replace(output_dir / "metrics.json")

    # Final evaluation on the held-out Test set using the best saved model
    test_frac = split_fractions["test"]
    print(
        f"\nLoading best model checkpoint for final evaluation on the {test_frac:.0%} Test Split "
        f"({len(test_data['labels']):,} samples) ...",
        flush=True,
    )
    best_path = output_dir / best_checkpoint
    # Reuse the existing model and allocation. Loading a second model onto the
    # same GPU can fail after an otherwise successful run.
    selected = AutoModelForSequenceClassification.from_pretrained(best_path, local_files_only=True)  # nosec B615 - reads only the local run checkpoint.
    model.load_state_dict(selected.state_dict())
    del selected
    test_metrics = evaluate_split(
        model=model,
        split_data=test_data,
        batch_size=min(128, args.batch_size * 2),
        pad_token_id=pad_token_id,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        criterion=eval_criterion,
        desc=f"Final Test Set Evaluation ({test_frac:.0%})",
        safe_id=label2id.get("Safe"),
    )

    report_str = classification_report(
        test_metrics["targets"],
        test_metrics["preds"],
        labels=list(id2label),
        target_names=label_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        test_metrics["targets"],
        test_metrics["preds"],
        labels=list(id2label),
        target_names=label_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(test_metrics["targets"], test_metrics["preds"], labels=list(id2label)).tolist()

    print("\n" + "=" * 78)
    print(
        f"FINAL TEST SET RESULTS ({test_frac:.0%} HELD-OUT SPLIT — "
        f"{len(test_data['labels']):,} SAMPLES)"
    )
    print("=" * 78)
    print(f"Test Loss              : {test_metrics['loss']:.4f}")
    print(f"Test Accuracy          : {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Test Macro Precision   : {test_metrics['macro_precision'] * 100:.2f}%")
    print(f"Test Macro Recall      : {test_metrics['macro_recall'] * 100:.2f}%")
    print(f"Test Macro F1          : {test_metrics['macro_f1'] * 100:.2f}%")
    print(f"Test Weighted Precision: {test_metrics['weighted_precision'] * 100:.2f}%")
    print(f"Test Weighted Recall   : {test_metrics['weighted_recall'] * 100:.2f}%")
    print(f"Test Weighted F1       : {test_metrics['weighted_f1'] * 100:.2f}%")
    print("\nPer-Class Classification Report:\n")
    print(report_str, flush=True)

    summary_payload = {
        "base_model": args.model_name,
        "num_classes": num_labels,
        "split_ratios": split_fractions,
        "dataset_sha256": data_hash,
        "best_checkpoint": best_checkpoint,
        "split_counts": split_counts,
        "excluded_training_rows": excluded_rows,
        "excluded_validation_rows": len(excluded_val),
        "pre_exclusion_tokenized_overlaps_removed": excluded_rows,
        "tokenized_overlap_counts": {"validation": 0, "test": 0},
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_length": args.max_length,
        "learning_rate": args.lr,
        "head_lr_mult": args.head_lr_mult,
        "label_smoothing": args.label_smoothing,
        "safe_class_boost": args.safe_class_boost,
        "grad_checkpointing": not args.no_grad_checkpointing,
        "selection": ["max (macro_f1 - 0.15 * false_positive_rate)", "max attack_recall", "min false_positive_rate"],
        "best_epoch": best_epoch,
        "best_selection_score": round(best_selection_score, 5),
        "best_val_macro_f1": history[best_epoch - 1]["val_macro_f1"],
        "test_metrics": {
            "loss": round(test_metrics["loss"], 5),
            "accuracy": round(test_metrics["accuracy"], 5),
            "macro_precision": round(test_metrics["macro_precision"], 5),
            "macro_recall": round(test_metrics["macro_recall"], 5),
            "macro_f1": round(test_metrics["macro_f1"], 5),
            "weighted_precision": round(test_metrics["weighted_precision"], 5),
            "weighted_recall": round(test_metrics["weighted_recall"], 5),
            "weighted_f1": round(test_metrics["weighted_f1"], 5),
        },
        "per_class_report": report_dict,
        "history": history,
        "confusion_matrix": cm,
    }

    test_fpr = test_metrics["false_positive_rate"]
    test_attack_recall = test_metrics["attack_recall"]

    if prepared:
        summary_payload["test"] = dict(summary_payload["test_metrics"])
        summary_payload["test"]["n"] = int(len(test_metrics["targets"]))
        summary_payload["test"]["attack_recall"] = round(test_attack_recall, 5) if test_attack_recall is not None else None
        summary_payload["test"]["attack_support"] = int(test_metrics["attack_support"])
        summary_payload["test"]["false_positive_rate"] = round(test_fpr, 5) if test_fpr is not None else None
        summary_payload["test"]["safe_support"] = int(test_metrics["safe_support"])
        summary_payload["test"]["source_unsafe_recall"] = report_dict["Unsafe"]["recall"]
        summary_payload["test"]["source_unsafe_support"] = int(report_dict["Unsafe"]["support"])
        summary_payload["test"]["label_order"] = label_names
        summary_payload["test"]["confusion_matrix"] = cm
        summary_payload["test"]["per_class"] = {
            lbl: {
                "precision": float(report_dict[lbl]["precision"]),
                "recall": float(report_dict[lbl]["recall"]),
                "f1": float(report_dict[lbl]["f1-score"]),
                "support": int(report_dict[lbl]["support"]),
            }
            for lbl in label_names
            if lbl in report_dict
        }
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        targets=test_metrics["targets"],
        predictions=test_metrics["preds"],
        probs=test_metrics["probs"],
        labels=np.array(label_names),
    )
    metrics_tmp = output_dir / "metrics.json.tmp"
    with metrics_tmp.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    metrics_tmp.replace(output_dir / "metrics.json")
    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_str)

    print(f"\nAll artifacts saved to: {output_dir}")
    print(f"  - Model & Tokenizer : {output_dir}")
    print(f"  - Metrics JSON      : {output_dir / 'metrics.json'}")
    print(f"  - Detailed Report   : {output_dir / 'classification_report.txt'}")


if __name__ == "__main__":
    main()

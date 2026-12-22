"""Read the prepared dataset with its shared split and label definitions."""

import hashlib
import json

import numpy as np


DEFAULT_LEARNING_RATES = {"promptguard2": 2e-5, "deberta": 2e-5, "modernbert": 3e-5}


def read_view(path, multiclass, strict):
    """Load selected records with original split membership and a fingerprint for the run."""
    splits = {name: [] for name in ("train", "validation", "test")}
    class_risk = {}
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            if type(row["llama_eval"]) is not bool:
                raise ValueError(f"Non-boolean verification flag on line {line_no}")
            if row["llama_eval"] and split != "test":
                raise ValueError(f"Verification example outside test on line {line_no}")
            if split not in splits:
                raise ValueError(f"Unknown split on line {line_no}: {split}")
            if not row["prompt_id"] or row["prompt_id"] in seen:
                raise ValueError(f"Missing or repeated prompt ID on line {line_no}")
            seen.add(row["prompt_id"])
            if multiclass and not row["modernbert_strict" if strict else "modernbert"]:
                continue
            risk = row["binary_label"]
            if risk not in ("Safe", "Unsafe"):
                raise ValueError(f"Invalid binary label on line {line_no}")
            category = row.get("category")
            label = category if multiclass else risk
            if not label or not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Missing text or label on line {line_no}")
            if split == "train":
                if class_risk.setdefault(label, risk) != risk:
                    raise ValueError(f"Ambiguous binary mapping for {label}")
            splits[split].append((row["text"], label, risk, bool(category and risk == "Unsafe")))
    labels = sorted(class_risk) if multiclass else ["Safe", "Unsafe"]
    expected = (12, 13) if multiclass else (2,)
    if len(class_risk) not in expected:
        raise ValueError(f"Training view contains {len(class_risk)} classes; expected {expected}")
    for split, rows in splits.items():
        if not rows or any(class_risk.get(label) != risk for _, label, risk, _ in rows):
            raise ValueError(f"{split} is empty or has labels inconsistent with the training view")
    return splits, labels, class_risk, digest.hexdigest()


def find_tokenized_split_overlap(train_data, eval_data) -> list[int]:
    """Return indices in eval_data whose truncated token ID sequence appears verbatim in train_data."""
    train_flat = train_data["flat_ids"]
    train_offsets = train_data["offsets"]
    train_seqs = {
        train_flat[int(train_offsets[i]) : int(train_offsets[i + 1])].tobytes()
        for i in range(len(train_data["labels"]))
    }
    eval_flat = eval_data["flat_ids"]
    eval_offsets = eval_data["offsets"]
    overlapping: list[int] = []
    for i in range(len(eval_data["labels"])):
        seq_bytes = eval_flat[int(eval_offsets[i]) : int(eval_offsets[i + 1])].tobytes()
        if seq_bytes in train_seqs:
            overlapping.append(i)
    return overlapping

def exclude_heldout_tokens(train, validation, test):
    """Remove training records indistinguishable from held-out records after tokenization."""
    overlap = set(find_tokenized_split_overlap(validation, train))
    overlap.update(find_tokenized_split_overlap(test, train))
    return _exclude_indices(train, overlap), len(overlap)


def isolate_validation(validation, test):
    """Keep the test set untouched and return indices for matching validation metadata."""
    overlap = set(find_tokenized_split_overlap(test, validation))
    return _exclude_indices(validation, overlap), overlap


def _exclude_indices(split, overlap):
    if not overlap:
        return split
    keep = np.ones(len(split["labels"]), dtype=bool)
    keep[list(overlap)] = False
    labels = split["labels"][keep]
    if set(labels) != set(split["labels"]):
        raise ValueError("Tokenized holdout overlap removes every example of a class in this split")
    lengths = split["lengths"][keep]
    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, dtype=np.int64, out=offsets[1:])
    filtered = {
        "labels": labels, "lengths": lengths, "offsets": offsets,
        "flat_ids": split["flat_ids"][np.repeat(keep, split["lengths"])],
    }
    if "typed_attack" in split:
        filtered["typed_attack"] = np.asarray(split["typed_attack"], dtype=bool)[keep]
    return filtered

"""Build disjoint guard splits without rewriting the original corpus or checkpoints."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from guard_pipeline import _checkpoint_dir, _checkpoint_fingerprint


def collisions(rows, signatures):
    """Prefer test over validation over training. Also identify unsafe legacy comparisons."""
    by_split = {name: set() for name in ("train", "validation", "test")}
    for row, signature in zip(rows, signatures, strict=True):
        by_split[row["split"]].add(signature)
    drop, legacy_test = set(), set()
    for row, signature in zip(rows, signatures, strict=True):
        split = row["split"]
        if (split != "test" and signature in by_split["test"]) or (
            split == "train" and signature in by_split["validation"]
        ):
            drop.add(row["prompt_id"])
        if split == "test" and (
            signature in by_split["train"] or signature in by_split["validation"]
        ):
            legacy_test.add(row["prompt_id"])
    return drop, legacy_test


def signatures_for(rows, tokenizer, length):
    import numpy as np

    for start in range(0, len(rows), 512):
        batch = [r["text"] for r in rows[start:start + 512]]
        tokens = tokenizer(batch, truncation=True, max_length=length, padding=False,
                           return_attention_mask=False, return_token_type_ids=False)
        for ids in tokens["input_ids"]:
            yield hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).digest()


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/guard_balanced/master.jsonl"))
    parser.add_argument("--models", type=Path, default=Path("models/guard_balanced"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new directory to preserve prior split artifacts")
    raw = args.data.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    del raw
    if len({r["prompt_id"] for r in rows}) != len(rows):
        parser.error("Duplicate prompt IDs")
    drop, legacy_test = set(), set()
    fingerprints = {}
    for key in ("promptguard2", "deberta", "modernbert"):
        checkpoint = _checkpoint_dir(args.models, key)
        metrics = json.loads((args.models / key / "metrics.json").read_text(encoding="utf8"))
        if not checkpoint or metrics["dataset_sha256"] != source_hash:
            parser.error(f"Missing or mismatched checkpoint for {key}")
        fingerprints[key] = _checkpoint_fingerprint(checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
        # Use every row even for the multiclass tokenizer. Calibration uses the full binary view.
        signatures = list(signatures_for(rows, tokenizer, int(metrics["max_length"])))
        excluded, legacy = collisions(rows, signatures)
        drop.update(excluded)
        legacy_test.update(legacy)
        print(f"{key}: {len(excluded)} split conflicts", flush=True)
    kept = [r for r in rows if r["prompt_id"] not in drop]
    for view in (None, "modernbert", "modernbert_strict"):
        labels = lambda data: {(r["split"], r["category"] if view else r["binary_label"])
                               for r in data if not view or r[view]}
        if labels(rows) != labels(kept):
            parser.error(f"Filtering removed an entire class in {view or 'binary'}")
    args.output.mkdir(parents=True)
    master = args.output / "master.jsonl"
    with master.open("xb") as stream:
        for row in kept:
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    report = dict(source_sha256=source_hash, dataset_sha256=hashlib.sha256(master.read_bytes()).hexdigest(),
                  checkpoint_fingerprints=fingerprints, split=Counter(r["split"] for r in kept),
                  removed=Counter(r["split"] for r in rows if r["prompt_id"] in drop),
                  legacy_excluded_test_ids=sorted(legacy_test))
    (args.output / "isolation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["split"], report["removed"])


if __name__ == "__main__":
    main()

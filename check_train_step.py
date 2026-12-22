"""Measure the real training loop's speed and memory usage at a given micro-batch size."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_promptguard2 import build_epoch_batches, collate_batch, tokenize_split
from guard_training_data import DEFAULT_LEARNING_RATES

DEFAULT_DATA = Path("data/guard_balanced/master.jsonl")
DEFAULT_MODEL = "meta-llama/Llama-Prompt-Guard-2-86M"


def _load_sample_split(data_path: Path, tokenizer, max_length: int, sample_limit: int) -> tuple[dict, int]:
    if data_path.suffix.lower() == ".pt":
        cached = torch.load(data_path, map_location="cpu", weights_only=True)
        split = cached.get("train") if isinstance(cached, dict) else None
        fields = ("flat_ids", "offsets", "lengths", "labels")
        if not isinstance(split, dict) or not all(isinstance(split.get(k), torch.Tensor) and split[k].ndim == 1 for k in fields):
            raise ValueError("Expected a tensor-only training cache with token IDs, offsets, lengths and labels.")
        train_data = {name: split[name].numpy() for name in fields}
        if not all(np.issubdtype(values.dtype, np.integer) for values in train_data.values()):
            raise ValueError("Expected integer tensors in the training cache.")
        labels, offsets, lengths = (train_data[k] for k in ("labels", "offsets", "lengths"))
        if (not len(labels) or len(lengths) != len(labels) or len(offsets) != len(labels) + 1
                or offsets[0] != 0 or offsets[-1] != len(train_data["flat_ids"])
                or np.any(labels < 0) or np.any(lengths <= 0) or not np.array_equal(np.diff(offsets), lengths)):
            raise ValueError("Invalid training cache dimensions.")
        num_labels = max(2, int(train_data["labels"].max()) + 1)
        return train_data, num_labels

    texts: list[str] = []
    raw_labels: list[str] = []
    if data_path.suffix.lower() == ".jsonl":
        with data_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split", "train") != "train":
                    continue
                text = str(row.get("text") or "").strip()
                label = str(row.get("binary_label") or row.get("category") or "").strip()
                if text and label:
                    texts.append(text)
                    raw_labels.append(label)
                    if len(texts) >= sample_limit:
                        break
    else:
        import pandas as pd

        df = pd.read_csv(data_path, nrows=sample_limit, encoding="utf-8-sig")
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            raw_text = row.get("Prompt")
            raw_label = row.get("Attack Type")
            if pd.isna(raw_text) or pd.isna(raw_label):
                continue
            text = str(raw_text).strip()
            label = str(raw_label).strip()
            if text and label:
                texts.append(text)
                raw_labels.append(label)

    if not texts:
        raise ValueError(f"No valid training samples found in {data_path}")

    unique_labels = sorted(set(raw_labels))
    label2id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    targets = np.array([label2id[lbl] for lbl in raw_labels], dtype=np.int64)
    encoded = tokenize_split(tokenizer, texts, targets, max_length=max_length, desc="Tokenizing benchmark sample", chunk_size=2048)
    return encoded, max(2, len(unique_labels))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to master.jsonl, CSV, or pre-tokenized .pt cache")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model ID or local checkpoint directory")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--bsz", type=int, default=24)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--clip", type=int, default=1)
    args = ap.parse_args()

    if not args.data.is_file():
        ap.error(f"Dataset or cache file not found: {args.data}")
    if min(args.bsz, args.steps, args.grad_accum, args.max_length) < 1:
        ap.error("--bsz, --steps, --grad-accum, and --max-length must be >= 1")

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA requested via --device cuda, but CUDA is unavailable on this machine.")
    device = torch.device("cuda" if use_cuda else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    sample_limit = max(512, args.bsz * args.steps * 2)
    train_data, num_labels = _load_sample_split(args.data, tokenizer, args.max_length, sample_limit)

    model = AutoModelForSequenceClassification.from_pretrained(  # nosec B615 - reads only a local checkpoint.
        args.model, num_labels=num_labels, ignore_mismatched_sizes=True, local_files_only=True
    ).float()
    use_amp = device.type == "cuda" and getattr(model.config, "model_type", "") != "deberta-v2"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))
    if hasattr(model, "deberta") and hasattr(model.deberta, "embeddings"):
        model.deberta.embeddings.word_embeddings.weight.requires_grad = False
    elif hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
        model.get_input_embeddings().requires_grad_(False)

    model.to(device)
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=DEFAULT_LEARNING_RATES["promptguard2"], weight_decay=0.01, fused=(device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(weight=torch.ones(num_labels, device=device, dtype=torch.float32))

    batches = build_epoch_batches(train_data, batch_size=args.bsz, shuffle=True, seed=42)
    selected_batches = batches[: args.steps]
    num_batches = len(selected_batches)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    samples = 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    for step, idx in enumerate(selected_batches, start=1):
        x, m, y = collate_batch(train_data, idx, pad_id, device)
        win_start = ((step - 1) // args.grad_accum) * args.grad_accum
        actual_accum = max(1, min(args.grad_accum, num_batches - win_start))
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss = criterion(model(input_ids=x, attention_mask=m).logits.float(), y) / actual_accum
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if step % args.grad_accum == 0 or step == num_batches:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                if args.clip:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                if args.clip:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        samples += len(idx)

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9
        free, total = torch.cuda.mem_get_info()
        mem_note = f"peak_alloc={peak:.2f} GB | free={free / 1e9:.2f}/{total / 1e9:.2f} GB"
    else:
        mem_note = "device=cpu"

    dt = max(1e-6, time.time() - t0)
    print(
        f"bsz={args.bsz} accum={args.grad_accum} clip={args.clip} steps={num_batches} | "
        f"{dt / max(1, num_batches) * 1000:.1f} ms/batch | {samples / dt:.1f} samples/s | {mem_note}",
        flush=True,
    )


if __name__ == "__main__":
    main()

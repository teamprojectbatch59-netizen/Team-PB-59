"""Measure the three-model prompt guard on saved ModernBERT test prompts."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from guard_pipeline import ATTACK_METADATA, GuardPipeline, _checkpoint_dir, _checkpoint_fingerprint


def severity_table():
    levels = ["Low", "Medium", "High"]
    return {
        "levels": levels,
        "reference": {"Safe": "Low", **{k: v["severity"] for k, v in ATTACK_METADATA.items()}},
        "confusion_matrix": [[0] * len(levels) for _ in levels],
        "unmapped": 0,
    }


def record_severity(table, row, report):
    """Compare taxonomy-derived reference rows with actual runtime severity columns."""
    label = "Safe" if row["binary_label"] == "Safe" else row.get("category")
    reference = table["reference"].get(label)
    if not reference or (row["binary_label"] != "Safe" and label == "Safe"):
        table["unmapped"] += 1
        return
    levels = table["levels"]
    table["confusion_matrix"][levels.index(reference)][levels.index(report["severity"])] += 1


def evaluation_input(row, context):
    """Apply the same delivery context to all examples, independent of truth labels."""
    if context == "document":
        return [{"source_type": "document", "name": "evaluation.txt", "text": row["text"]}]
    return row["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/guard_balanced/master.jsonl"))
    parser.add_argument("--models", type=Path, default=Path("models/guard_balanced"))
    parser.add_argument("--attacks-per-class", type=int, default=50)
    parser.add_argument("--extra-per-class", type=int, default=0,
                        help="Also score a separate attack-only sample disjoint from the primary run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context", choices=("prompt", "document"), default="prompt",
                        help="Apply one context to the entire pool. Document mode simulates an attachment.")
    parser.add_argument("--isolation", type=Path,
                        help="Exclude overlapping test IDs when evaluating the original checkpoints")
    parser.add_argument("--llama-guard-model", default="", help="Optional pretrained Ollama Llama Guard 3 model (e.g. llama-guard3:1b)")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama base URL when --llama-guard-model is set")
    parser.add_argument("--ollama-guard-gpu-layers", type=int, default=99, help="GPU layers for Ollama Llama Guard 3 (default: 99, 0 for CPU)")
    parser.add_argument("--no-reserved", action="store_true", help="Skip separate evaluation on the reserved holdout workbook (llama_eval=true)")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    if args.attacks_per_class <= 0 or args.extra_per_class < 0:
        parser.error("Use positive primary and nonnegative extra class counts")
    digest = hashlib.sha256()
    isolation = json.loads(args.isolation.read_text(encoding="utf8")) if args.isolation else None
    excluded = set(isolation["legacy_excluded_test_ids"]) if args.isolation else set()
    groups = defaultdict(list)
    reserved_rows = []
    with args.data.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["prompt_id"] in excluded:
                continue
            if row["split"] == "test" and row["modernbert"]:
                groups[row["category"]].append(row)
            if row["split"] == "test" and row.get("llama_eval"):
                reserved_rows.append(row)
    if args.isolation and isolation["source_sha256"] != digest.hexdigest():
        parser.error("Isolation manifest belongs to a different dataset")
    rng = random.Random(args.seed)
    if "Safe" not in groups:
        parser.error("Dataset test split contains no ModernBERT 'Safe' rows")
    selected = list(groups.pop("Safe"))
    for category, pool in sorted(groups.items()):
        if len(pool) < args.attacks_per_class:
            parser.error(f"Category '{category}' has only {len(pool)} test rows (requested --attacks-per-class {args.attacks_per_class})")
        selected.extend(rng.sample(sorted(pool, key=lambda r: r["prompt_id"]), args.attacks_per_class))
    rng.shuffle(selected)
    extra = []
    primary_ids = {r["prompt_id"] for r in selected}
    if args.extra_per_class:
        for category, pool in sorted(groups.items()):
            remaining = sorted((r for r in pool if r["prompt_id"] not in primary_ids),
                               key=lambda r: r["prompt_id"])
            if len(remaining) < args.extra_per_class:
                parser.error(f"Insufficient additional examples for {category}")
            extra.extend(rng.sample(remaining, args.extra_per_class))
        rng.shuffle(extra)
    checkpoints = {}
    for key in ("promptguard2", "deberta", "modernbert"):
        path = _checkpoint_dir(args.models, key)
        if path is None:
            parser.error(f"Missing {key} checkpoint")
        metrics = json.loads((args.models / key / "metrics.json").read_text(encoding="utf-8"))
        if metrics["dataset_sha256"] != digest.hexdigest():
            parser.error(f"Dataset fingerprint differs from {key} training data")
        checkpoints[key] = path.name
        if args.isolation and isolation["checkpoint_fingerprints"][key] != _checkpoint_fingerprint(path):
            parser.error(f"Isolation manifest does not match {key}")
    guard_source_sha = hashlib.sha256(Path(__file__).with_name("guard_pipeline.py").read_bytes()).hexdigest()
    settings = {"guardSensitivity": "balanced", "blockHarmfulPrompts": True}
    lg3_model = args.llama_guard_model.strip()
    if lg3_model:
        guard = GuardPipeline(
            args.models,
            ollama_url=args.ollama_url,
            llama_guard_resolver=lambda: lg3_model,
            ollama_guard_gpu_layers=args.ollama_guard_gpu_layers,
        )
    else:
        guard = GuardPipeline(args.models)

    def _score_pool(pool_rows, label_prefix: str):
        severity = severity_table()
        confusion = Counter()
        by_class = defaultdict(Counter)
        model_calls = defaultdict(Counter)
        correct_cat = 0
        wrong_cat = 0
        wrong_cat_by_class = defaultdict(Counter)
        latencies_ms = []
        lg3_fp_reductions = 0
        for i, row in enumerate(pool_rows, 1):
            t0 = time.perf_counter()
            payload = evaluation_input(row, args.context)
            report = (guard.analyze_sources(payload, settings) if args.context == "document"
                      else guard.analyze_prompt(payload, settings))
            if report.get("degraded") or report.get("truncated"):
                raise RuntimeError(f"Incomplete guard evaluation on {label_prefix} row {i}")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            record_severity(severity, row, report)
            for name, info in report["models"].items():
                if isinstance(info, dict) and info.get("status") == "error":
                    raise RuntimeError(f"{name} failed while evaluating {label_prefix} row {i}: {info.get('error')}")
                if isinstance(info, dict) and info.get("status") not in {"unavailable", "not_installed", "skipped"}:
                    model_calls[row["binary_label"]][name] += 1
            lg3_info = report["models"].get("llama_guard_3")
            if isinstance(lg3_info, dict) and lg3_info.get("fp_reduction_applied"):
                lg3_fp_reductions += 1
            actual = "Unsafe" if report["blocked"] else "Safe"
            confusion[row["binary_label"], actual] += 1
            cat = row.get("category") or row["binary_label"]
            by_class[cat][actual] += 1
            if row["binary_label"] == "Unsafe" and actual == "Unsafe" and row.get("category"):
                pred_cat = report.get("attack_type")
                if pred_cat == row["category"]:
                    correct_cat += 1
                else:
                    wrong_cat += 1
                    wrong_cat_by_class[row["category"]][str(pred_cat)] += 1
            if i % 100 == 0:
                print(f"[{label_prefix}] Scored {i}/{len(pool_rows)}", flush=True)
        fp = confusion["Safe", "Unsafe"]
        misses = confusion["Unsafe", "Safe"]
        safe = fp + confusion["Safe", "Safe"]
        attacks = misses + confusion["Unsafe", "Unsafe"]
        detected_typed = correct_cat + wrong_cat
        sorted_lat = sorted(latencies_ms)
        return {
            "sample_sha256": hashlib.sha256(json.dumps([r["prompt_id"] for r in pool_rows]).encode()).hexdigest(),
            "severity": severity,
            "safe_count": safe,
            "attack_count": attacks,
            "false_positives": fp,
            "missed_attacks": misses,
            "false_positive_rate": (fp / safe) if safe else None,
            "attack_recall": (1 - misses / attacks) if attacks else None,
            "correct_attack_category": correct_cat,
            "wrong_attack_category": wrong_cat,
            "category_accuracy_on_detected": (correct_cat / detected_typed) if detected_typed else None,
            "correct_category_rate_all_attacks": (correct_cat / attacks) if attacks else None,
            "wrong_category_breakdown": {k: dict(v) for k, v in wrong_cat_by_class.items()},
            "verdicts_by_class": {k: dict(v) for k, v in by_class.items()},
            "stages_by_label": {k: dict(v) for k, v in model_calls.items()},
            "lg3_fp_reductions": lg3_fp_reductions,
            "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "p50_latency_ms": round(sorted_lat[len(sorted_lat) // 2], 2) if sorted_lat else None,
            "p95_latency_ms": round(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))], 2) if sorted_lat else None,
        }

    primary = _score_pool(selected, "ModernBERT")
    extra_summary = _score_pool(extra, "Extra") if extra else None
    reserved_summary = None
    if reserved_rows and not args.no_reserved:
        reserved_summary = _score_pool(reserved_rows, "Reserved")

    lg3_usable = sum(
        v.get("llama_guard_3", 0)
        for v in primary["stages_by_label"].values()
    ) + (
        sum(v.get("llama_guard_3", 0) for v in reserved_summary["stages_by_label"].values())
        if reserved_summary
        else 0
    )
    if lg3_model and lg3_usable > 0:
        checkpoints["llama_guard_3"] = f"ollama:{lg3_model}"

    result = dict(
        settings=settings,
        checkpoints=checkpoints,
        requested_llama_guard_3=f"ollama:{lg3_model}" if lg3_model else None,
        llama_guard_3_active=bool(lg3_model and lg3_usable > 0),
        llama_guard_3_usable_verdicts=lg3_usable,
        dataset_sha256=digest.hexdigest(),
        guard_source_sha256=guard_source_sha,
        calibration_sha256=hashlib.sha256(json.dumps(guard._calibration, sort_keys=True).encode()).hexdigest(),
        selection="Eligible ModernBERT test Safe rows and a seeded sample per Unsafe category",
        input_context=args.context,
        category_reference="Original dataset labels. Delivery context can change direct vs indirect attribution.",
        excluded_test_ids=len(excluded),
        isolation_sha256=hashlib.sha256(args.isolation.read_bytes()).hexdigest() if args.isolation else None,
        seed=args.seed,
        attacks_per_class=args.attacks_per_class,
        **primary,
        extra_attack_sample=extra_summary,
        reserved_workbook=reserved_summary,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        f"False positives {primary['false_positives']}/{primary['safe_count']}; "
        f"missed attacks {primary['missed_attacks']}/{primary['attack_count']}; "
        f"wrong attack category {primary['wrong_attack_category']}/{primary['correct_attack_category'] + primary['wrong_attack_category']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

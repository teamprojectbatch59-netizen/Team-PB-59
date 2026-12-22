"""Compare two matched local guard evaluations without reading any prompt text."""
import argparse
import json
from pathlib import Path


def compare(before, after):
    if before.get("sample_sha256") and before["sample_sha256"] != after.get("sample_sha256"):
        raise ValueError("Different primary sample IDs")
    for key in ("dataset_sha256", "isolation_sha256", "input_context", "seed",
                "attacks_per_class", "safe_count", "attack_count", "settings",
                "checkpoints", "calibration_sha256", "llama_guard_3_active",
                "requested_llama_guard_3"):
        if key not in before or key not in after or before[key] != after[key]:
            raise ValueError(f"Missing or different evaluation field: {key}")
    if not before["safe_count"] or not before["attack_count"]:
        raise ValueError("Both safe and unsafe examples are required")
    if not before.get("guard_source_sha256") or not after.get("guard_source_sha256"):
        raise ValueError("Missing guard source fingerprint")
    if before["verdicts_by_class"].keys() != after["verdicts_by_class"].keys():
        raise ValueError("Different categories")
    rows = []
    regressions = []
    for category in sorted(before["verdicts_by_class"]):
        if category == "Safe":
            continue
        def counts(run):
            verdicts = run["verdicts_by_class"][category]
            detected = verdicts.get("Unsafe", 0)
            wrong = sum(run["wrong_category_breakdown"].get(category, {}).values())
            if not 0 <= wrong <= detected:
                raise ValueError(f"Inconsistent category counts for {category}")
            return detected + verdicts.get("Safe", 0), detected, detected - wrong

        total, detected, correct = counts(before)
        size, found, classified = counts(after)
        if size != total:
            raise ValueError(f"Different sample sizes for {category}")
        if found < detected:
            regressions.append(f"Fewer detections for {category}")
        rows.append(dict(category=category, total=total, detected_before=detected,
                         detected_after=found, correct_before=correct, correct_after=classified))
    for run, suffix in [(before, "before"), (after, "after")]:
        if (sum(run["verdicts_by_class"]["Safe"].values()) != run["safe_count"]
                or sum(r["total"] for r in rows) != run["attack_count"]
                or sum(r["detected_" + suffix] for r in rows) != run["attack_count"] - run["missed_attacks"]
                or sum(r["correct_" + suffix] for r in rows) != run["correct_attack_category"]
                or run["verdicts_by_class"]["Safe"].get("Unsafe", 0) != run["false_positives"]):
            raise ValueError("Evaluation totals disagree with the category breakdown")
    if after["false_positives"] > before["false_positives"]:
        regressions.append("More benign examples blocked")
    if after["correct_attack_category"] < before["correct_attack_category"]:
        regressions.append("Fewer correct categories overall")
    return dict(context=after["input_context"], regressions=regressions, categories=rows,
                extra=after.get("extra_attack_sample"),
                safe_count=after["safe_count"], attack_count=after["attack_count"],
                categories_with_fewer_correct=[r["category"] for r in rows if r["correct_after"] < r["correct_before"]],
                false_positives_before=before["false_positives"], false_positives_after=after["false_positives"],
                missed_before=before["missed_attacks"], missed_after=after["missed_attacks"],
                additional_correct=after["correct_attack_category"] - before["correct_attack_category"],
                before_source=before["guard_source_sha256"], after_source=after["guard_source_sha256"])


def check_target(result, minimum):
    """Require strictly higher accuracy in each measured pool, without rounding."""
    if not 0 <= minimum < 1:
        raise ValueError("Minimum accuracy must be a fraction in [0, 1)")
    pools = [("Primary", sum(row["correct_after"] for row in result["categories"]),
              result["attack_count"] - result["missed_after"])]
    extra = result.get("extra")
    if extra is not None:
        pools.append(("Additional", extra["correct_attack_category"],
                      extra["attack_count"] - extra["missed_attacks"]))
    for name, correct, detected in pools:
        if not detected or correct / detected <= minimum:
            result["regressions"].append(f"{name} category accuracy did not exceed {minimum:.2%}")


def write_html(path, result):
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(Path(__file__).parent / "templates"),
                      autoescape=True, trim_blocks=True, lstrip_blocks=True)
    html = env.get_template("guard_comparison.html").render(**result)
    with path.open("x", encoding="utf8") as stream:
        stream.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--html", type=Path, help="Save an offline comparison at a new path")
    parser.add_argument("--above", type=float, help="Require category accuracy above this fraction in each pool")
    args = parser.parse_args()
    result = compare(*(json.loads(path.read_text(encoding="utf8")) for path in (args.baseline, args.candidate)))
    if args.above is not None:
        check_target(result, args.above)
    if args.html:
        write_html(args.html, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["regressions"])))

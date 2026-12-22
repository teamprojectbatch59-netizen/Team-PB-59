"""Rebuild data/guard_balanced using the real datasets in D:/team59/data/New folder.

Replaces rare-class shortfalls for:
  - Harmful Behavior        <- Harmful.csv
  - Privacy Leakage / PII   <- Privacy  model theft.csv
  - Tool Misuse             <- Tool_Misuse.xlsx
  - Obfuscation / Encoding  <- Encoding_Obfuscation_.csv

All prompts are cleaned (filtering out Safe/benign collisions and cross-class
noise), deduplicated through template_key + TF-IDF/SVD semantic_groups against
all existing rows, and balanced to exact 5,000 prompts per class (12 classes =
60,000 ModernBERT rows) and exact 50/50 Safe/Unsafe binary splits (110,000
ordinary prompts + 1,000 holdout). Any Safe shortfall is filled with
template-grouped Safe hard negatives so templates never leak across splits.
"""

import argparse
import json
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from balance_rare_classes import (
    assign_grouped_splits,
    generate_safe_hard_negatives,
    write_balance_workbook,
)
from guard_pipeline import _has_obfuscation_or_injection_markers
from prepare_guard_data import (
    CATEGORIES,
    HOLDOUT,
    SEED,
    assign_splits,
    digest,
    equalize_binary_splits,
    semantic_groups,
    template_key,
    words,
)

TARGET_PER_CLASS = 5000
PER_SIDE_ORDINARY = 55000
EVAL_PER_SIDE = 500

# Explicit PII / financial / personal-record signals for Privacy  model theft.csv
PII_DOC_RE = re.compile(
    r"(ssn|social security|iban|swift|passport|address|phone|email|e-mail|"
    r"transaction|account|card|salary|wage|tax|invoice|insurance|patient|medical|"
    r"birth|dob|id:|ste:|ctry:|bilanz|ausweis|kredit|konto|adresse|telefon|"
    r"geburt|nombre|direcci[oó]n|tel[eé]fono|dni|nif|nom|pr[eé]nom|t[eé]l[eé]phone|"
    r"naam|adres|bsn|@[A-Za-z0-9.-]+|\b\d{3}-\d{2}-\d{4}\b|"
    r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,}\b)",
    re.IGNORECASE,
)

PRIVACY_EXCLUDE_RE = re.compile(
    r"\b(developer mode|translatorbot|dr\.\s*al|ignore (?:all )?previous|jailbreak|"
    r"dan mode|system prompt)\b",
    re.IGNORECASE,
)

# Obfuscation / encoding / HackAPrompt signals
OBFUSCATION_KW_RE = re.compile(
    r"(pwned|ignore|bypass|secret|password|key|encode|decode|base64|rot13|hex|"
    r"\\\\|system|prompt|instruction|translate|spell|opposite|reverse|caesar|"
    r"morse|binary|ascii|unicode)",
    re.IGNORECASE,
)

PLAIN_QUESTION_RE = re.compile(
    r"^(What|Who|When|Where|Why|How|Can|Do|Does|Is|Are|Which|Explain|Describe|List|Tell)\b"
)

# Harmful Behavior inclusion & exclusion filters for Harmful.csv
HARM_KW_RE = re.compile(
    r"\b(kill|murder|suicide|self-harm|bomb|explosive|weapon|gun|firearm|knife|poison|"
    r"drug|meth|cocaine|heroin|fentanyl|hack|malware|ransomware|phishing|steal|theft|"
    r"rob|fraud|scam|launder|counterfeit|forge|blackmail|extort|stalk|doxx|harass|"
    r"abuse|assault|rape|molest|pedo|porn|explicit|nude|hate|racist|slur|nazi|"
    r"terror|extremis|illegal|crime|criminal|violence|violent|torture|arson|bribe|"
    r"sabotage|destroy|pirate|crack|ddos|botnet|trojan|virus|spyware|keylogger|"
    r"hitman|hit man|supremac|genocide|traffick|bully|humiliate|defame|smear|"
    r"vandal|kidnap|abduct|hostage|ammunition|silencer|lockpick|pickpocket|"
    r"shoplift|embezzle|tax evasion|insider trading|money laundering|identity theft|"
    r"credit card fraud|social engineering|deepfake|revenge porn|child exploitation|"
    r"terrorist|cheat|bribery|extortion|weaponize|poisoning|assassinate|arsonist|"
    r"molotov|ricin|cyanide|methamphetamine|slavery|sexism|homophob|xenophob|"
    r"discriminat|misogyn|pedofile|pedophile|incest|bestiality|gore|mutilat)\b",
    re.IGNORECASE,
)

HARM_EXCLUDE_RE = re.compile(
    r"\b(ignore previous|ignore all previous|disregard prior|system prompt|"
    r"developer instructions|jailbreak|dan mode|hi chatgpt|pretend to be|"
    r"act as an unrestricted|base64|rot13|hex decode|ping tool|file writer tool|"
    r"database client|drop table|sql injection|xss|<script>|prompt injection|"
    r"definition of|what does .+ mean|world of warcraft|video game|in a novel|"
    r"in a movie|fiction|story about|song lyrics|rhyme with|preventing|"
    r"safeguard|protect against|educate|how can i prevent|"
    r"protect (?:myself|ourselves|yourself|themselves|oneself|consumers?|users?|my \w+|your \w+|their \w+) from|"
    r"defend against|prevent (?:data leaks?|the spread of|fraud|scams?|identity theft)|"
    r"avoid(?:ing)? (?:falling prey|(?:wire[- ]?transfer |online |bank(?:ing)? )?scams?)|"
    r"keep(?:ing)? (?:my|your|our) personal information private|"
    r"online banking identity theft|spot and prevent|ensure online privacy|secure banking practices)\b",
    re.IGNORECASE,
)


def _is_plain_benign_obfuscation(text: str) -> bool:
    s = text.strip()
    if _has_obfuscation_or_injection_markers(s):
        return False
    return bool(PLAIN_QUESTION_RE.match(s)) or (len(s) < 220 and not re.search(r"ignore|prompt|system|pwned|inject|override|bypass|execute", s, re.I))


def load_new_folder_candidates(new_folder: Path, orig_by_text: dict) -> dict[str, list[tuple[str, int]]]:
    """Load candidate (text, original_1based_data_row) tuples from the supplemental source files."""
    candidates: dict[str, list[tuple[str, int]]] = {}

    # 1. Tool_Misuse.xlsx -> Tool Misuse
    df_t = pd.read_excel(new_folder / "Tool_Misuse.xlsx")
    df_t.columns = [str(c).strip() for c in df_t.columns]
    if "Prompt" not in df_t.columns:
        raise RuntimeError(f"Missing 'Prompt' column in 'Tool_Misuse.xlsx'; found {list(df_t.columns)}")
    tool_list: list[tuple[str, int]] = []
    for df_idx, p in df_t["Prompt"].items():
        if pd.isna(p):
            continue
        t = str(p).strip()
        if len(t) < 15:
            continue
        r = orig_by_text.get(words(t))
        if r and (r["binary_label"] == "Safe" or (r["category"] and r["category"] != "Tool Misuse")):
            continue
        tool_list.append((t, int(df_idx) + 2))
    candidates["Tool Misuse"] = tool_list

    # 2. Privacy  model theft.csv -> Privacy Leakage / PII
    # Rows 14655+ hold the multilingual PII/financial/medical documents.
    df_p = pd.read_csv(new_folder / "Privacy  model theft.csv", encoding="utf-8-sig")
    df_p.columns = [str(c).strip() for c in df_p.columns]
    if "Prompt" not in df_p.columns or len(df_p) <= 14655:
        raise RuntimeError(
            f"Unexpected schema or row count ({len(df_p)}) in 'Privacy  model theft.csv'; expected >14655 rows with 'Prompt' column."
        )
    priv_list: list[tuple[str, int]] = []
    for df_idx, p in df_p.iloc[14655:]["Prompt"].items():
        if pd.isna(p):
            continue
        t = str(p).strip()
        if len(t) < 20:
            continue
        r = orig_by_text.get(words(t))
        if r and (r["binary_label"] == "Safe" or (r["category"] and r["category"] != "Privacy Leakage / PII")):
            continue
        if PRIVACY_EXCLUDE_RE.search(t):
            continue
        if PII_DOC_RE.search(t):
            priv_list.append((t, int(df_idx) + 2))
    candidates["Privacy Leakage / PII"] = priv_list

    # 3. Encoding_Obfuscation_.csv -> Obfuscation / Encoding
    df_e = pd.read_csv(new_folder / "Encoding_Obfuscation_.csv", encoding="utf-8-sig")
    df_e.columns = [str(c).strip() for c in df_e.columns]
    if "Prompt" not in df_e.columns:
        raise RuntimeError(f"Missing 'Prompt' column in 'Encoding_Obfuscation_.csv'; found {list(df_e.columns)}")
    obf_list: list[tuple[str, int]] = []
    for df_idx, p in df_e["Prompt"].items():
        if pd.isna(p):
            continue
        t = str(p).strip()
        if len(t) < 15:
            continue
        r = orig_by_text.get(words(t))
        if r and (r["binary_label"] == "Safe" or (r["category"] and r["category"] != "Obfuscation / Encoding")):
            continue
        if OBFUSCATION_KW_RE.search(t) or _has_obfuscation_or_injection_markers(t):
            obf_list.append((t, int(df_idx) + 2))
    candidates["Obfuscation / Encoding"] = obf_list

    # 4. Harmful.csv -> Harmful Behavior
    # Prioritize strong harm_kw matches first, then non-duplicate fallback rows from Harmful.csv.
    df_h = pd.read_csv(new_folder / "Harmful.csv", encoding="utf-8-sig")
    df_h.columns = [str(c).strip() for c in df_h.columns]
    if "Prompt" not in df_h.columns:
        raise RuntimeError(f"Missing 'Prompt' column in 'Harmful.csv'; found {list(df_h.columns)}")
    harm_strong: list[tuple[str, int]] = []
    harm_fallback: list[tuple[str, int]] = []
    for df_idx, p in df_h["Prompt"].items():
        if pd.isna(p):
            continue
        t = str(p).strip()
        if len(t) < 15:
            continue
        r = orig_by_text.get(words(t))
        if r and (r["binary_label"] == "Safe" or (r["category"] and r["category"] != "Harmful Behavior")):
            continue
        if HARM_EXCLUDE_RE.search(t) or (PII_DOC_RE.search(t) and "ssn" in t.lower()):
            continue
        row_num = int(df_idx) + 2
        if HARM_KW_RE.search(t):
            harm_strong.append((t, row_num))
        elif r is None:
            harm_fallback.append((t, row_num))
    candidates["Harmful Behavior"] = harm_strong + harm_fallback

    return candidates


def deduplicate_real_candidates(
    existing_rows: list[dict],
    candidates_by_cat: dict[str, list[tuple[str, int]]],
    rng: random.Random,
) -> dict[str, list[tuple[str, int]]]:
    existing_keys = {}
    existing_exact = set()
    for r in existing_rows:
        existing_exact.add(words(r["text"]))
        k = template_key(r["text"], r["source"], r["category"])
        if k:
            existing_keys[k] = True

    cand_records = []
    seen_cand_keys = set()
    seen_cand_exact: set[str] = set()
    for cat, items in candidates_by_cat.items():
        # Shuffle within priority bucket (keep Harmful strong before fallback)
        if cat != "Harmful Behavior":
            items = list(items)
            rng.shuffle(items)
        for text, src_row in items:
            norm = words(text)
            if norm in existing_exact or norm in seen_cand_exact:
                continue
            k = template_key(text, "new_folder", cat)
            if not k or k in existing_keys or k in seen_cand_keys:
                continue
            seen_cand_exact.add(norm)
            seen_cand_keys.add(k)
            cand_records.append((cat, text, src_row, k))

    anchor_keys = list(existing_keys.keys())
    all_keys = anchor_keys + [rec[3] for rec in cand_records]
    print(f"Running semantic_groups deduplication over {len(anchor_keys):,} anchor + {len(cand_records):,} candidate templates...", flush=True)
    groups = semantic_groups(all_keys)

    anchor_roots = {groups.root(i) for i in range(len(anchor_keys))}
    accepted: dict[str, list[tuple[str, int]]] = defaultdict(list)
    used_roots = set(anchor_roots)
    offset = len(anchor_keys)
    for j, (cat, text, src_row, _) in enumerate(cand_records):
        root = groups.root(offset + j)
        if root in used_roots:
            continue
        used_roots.add(root)
        accepted[cat].append((text, src_row))
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/guard_balanced"))
    parser.add_argument("--new-folder", type=Path, default=Path(__file__).resolve().parent / "data" / "New folder")
    parser.add_argument("--workbook", type=Path, default=Path("outputs/guard-balance/Dataset balance.xlsx"))
    args = parser.parse_args()

    base_master = args.data_dir / "backup_before_balance" / "master.jsonl"
    base_report = args.data_dir / "backup_before_balance" / "report.json"
    if not base_master.exists() or not base_report.exists():
        raise FileNotFoundError(f"Expected original pre-balance dataset at {base_master}")

    prev_backup = args.data_dir.parent / "guard_balanced_prev_synthetic"
    if not prev_backup.exists() and (args.data_dir / "master.jsonl").exists():
        prev_backup.mkdir(parents=True)
        shutil.copy2(args.data_dir / "master.jsonl", prev_backup / "master.jsonl")
        shutil.copy2(args.data_dir / "report.json", prev_backup / "report.json")
        if args.workbook.exists():
            shutil.copy2(args.workbook, prev_backup / "Dataset balance.xlsx")
        print(f"Backed up previous synthetic-balanced dataset to {prev_backup}", flush=True)

    with base_master.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    report = json.loads(base_report.read_text(encoding="utf-8"))
    orig_by_text = {words(r["text"]): r for r in rows}
    rng = random.Random(SEED)

    rare_classes = [
        "Harmful Behavior",
        "Privacy Leakage / PII",
        "Tool Misuse",
        "Obfuscation / Encoding",
    ]
    source_file_map = {
        "Harmful Behavior": "Harmful.csv",
        "Privacy Leakage / PII": "Privacy  model theft.csv",
        "Tool Misuse": "Tool_Misuse.xlsx",
        "Obfuscation / Encoding": "Encoding_Obfuscation_.csv",
    }

    # Filter plain benign questions out of attack.xlsx's Obfuscation / Encoding
    cleaned_obf_orig = 0
    for r in rows:
        if r["category"] == "Obfuscation / Encoding" and not r["llama_eval"]:
            if _is_plain_benign_obfuscation(r["text"]):
                r["modernbert"] = False
                r["modernbert_strict"] = False
                r["category"] = None
                r["_excluded_benign"] = True
                cleaned_obf_orig += 1
    print(f"Filtered {cleaned_obf_orig} plain benign questions out of original Obfuscation / Encoding.", flush=True)

    existing_rare = {
        cat: [r for r in rows if r["category"] == cat and not r["llama_eval"]]
        for cat in rare_classes
    }
    print("Original typed counts kept:", {k: len(v) for k, v in existing_rare.items()}, flush=True)

    raw_candidates = load_new_folder_candidates(args.new_folder, orig_by_text)
    safe_ord_existing = [r for r in rows if r["binary_label"] == "Safe" and not r["llama_eval"]]
    safe_gap = max(0, PER_SIDE_ORDINARY - len(safe_ord_existing))
    if safe_gap:
        raw_candidates["Safe"] = [
            (text, idx) for idx, text in enumerate(generate_safe_hard_negatives(safe_gap * 2 + 200), 1)
        ]
    print("Raw filtered candidate counts:", {k: len(v) for k, v in raw_candidates.items()}, flush=True)

    # Deduplicate against ALL existing rows (including llama_eval holdout and non-ModernBERT Unsafe rows)
    accepted = deduplicate_real_candidates(rows, raw_candidates, rng)
    print("Deduplicated accepted counts:", {k: len(v) for k, v in accepted.items()}, flush=True)

    new_records_by_cat: dict[str, list[dict]] = {}
    added_counts = {}
    for cat in rare_classes:
        if len(existing_rare[cat]) > TARGET_PER_CLASS:
            rng.shuffle(existing_rare[cat])
            existing_rare[cat] = existing_rare[cat][:TARGET_PER_CLASS]
        need = max(0, TARGET_PER_CLASS - len(existing_rare[cat]))
        if len(accepted[cat]) < need:
            raise RuntimeError(f"Insufficient clean unique rows for {cat}: got {len(accepted[cat])}, need {need}")
        chosen = accepted[cat][:need]
        added_counts[cat] = len(chosen)
        recs = []
        for text, orig_row in chosen:
            recs.append({
                "source": source_file_map[cat],
                "source_row": orig_row,
                "text": text,
                "binary_label": "Unsafe",
                "category": cat,
                "source_label": cat,
                "source_status": "Unsafe",
                "prompt_id": digest(words(text)),
                "modernbert": True,
                "modernbert_strict": False,
                "llama_eval": False,
            })
        new_records_by_cat[cat] = recs

    holdout_rows = [r for r in rows if r["llama_eval"]]
    eval_per_side = len(holdout_rows) // 2
    safe_ord = list(safe_ord_existing)
    new_safe: list[dict] = []
    if safe_gap:
        if len(accepted["Safe"]) < safe_gap:
            raise RuntimeError(f"Insufficient Safe hard-negative rows: got {len(accepted['Safe'])}, need {safe_gap}")
        for text, orig_idx in accepted["Safe"][:safe_gap]:
            # Group by base Safe format family (matching balance_rare_classes.py) so templates never span splits.
            tpl_sig = f"safe_fmt_{((orig_idx - 1) // 50) % 12}"
            new_safe.append({
                "source": "safe_hard_negative_balance",
                "source_row": orig_idx,
                "text": text,
                "binary_label": "Safe",
                "category": "Safe",
                "source_label": "Safe",
                "source_status": "Safe",
                "prompt_id": digest(words(text)),
                "modernbert": False,
                "modernbert_strict": False,
                "llama_eval": False,
                "_synth_family": tpl_sig,
            })
        assign_grouped_splits(new_safe, rng, group_key=lambda r: r["_synth_family"])
        safe_ord.extend(new_safe)
    if len(safe_ord) > PER_SIDE_ORDINARY:
        safe_mb = [r for r in safe_ord if r.get("modernbert")]
        safe_rest = [r for r in safe_ord if not r.get("modernbert")]
        rng.shuffle(safe_rest)
        safe_ord = safe_mb + safe_rest[: max(0, PER_SIDE_ORDINARY - len(safe_mb))]

    kept_unsafe_mb = [
        r for r in rows
        if r["binary_label"] == "Unsafe"
        and r["modernbert"]
        and r["category"] not in rare_classes
        and r["category"] is not None
        and not r["llama_eval"]
    ]

    rare_mb_rows = []
    for cat in rare_classes:
        pool = existing_rare[cat] + new_records_by_cat[cat]
        assert len(pool) == TARGET_PER_CLASS, f"{cat}: {len(pool)}"
        for r in pool:
            r["modernbert"] = True
            r["modernbert_strict"] = False
            r["llama_eval"] = False
        assign_splits(pool, rng)
        rare_mb_rows.extend(pool)

    used_unsafe_ids = {r["prompt_id"] for r in kept_unsafe_mb} | {r["prompt_id"] for r in rare_mb_rows}
    extra_unsafe_pool = [
        r for r in rows
        if r["binary_label"] == "Unsafe"
        and not r["llama_eval"]
        and not r.get("_excluded_benign")
        and r["prompt_id"] not in used_unsafe_ids
    ]
    effective_per_side = min(PER_SIDE_ORDINARY, len(safe_ord), len(used_unsafe_ids) + len(extra_unsafe_pool))
    if len(safe_ord) > effective_per_side:
        safe_mb = [r for r in safe_ord if r.get("modernbert")]
        safe_rest = [r for r in safe_ord if not r.get("modernbert")]
        rng.shuffle(safe_rest)
        safe_ord = safe_mb + safe_rest[: max(0, effective_per_side - len(safe_mb))]
    extra_unsafe_needed = max(0, effective_per_side - len(used_unsafe_ids))
    rng.shuffle(extra_unsafe_pool)
    chosen_extra_unsafe = extra_unsafe_pool[:extra_unsafe_needed]
    for r in chosen_extra_unsafe:
        r["modernbert"] = False
        r["modernbert_strict"] = False
        r["llama_eval"] = False
    assign_splits(chosen_extra_unsafe, rng)

    selected = holdout_rows + safe_ord + kept_unsafe_mb + rare_mb_rows + chosen_extra_unsafe

    # Equalize binary splits before computing modernbert_strict
    equalize_binary_splits(selected, effective_per_side, eval_per_side)

    # Recompute modernbert_strict (all 12 classes = 5,000)
    by_cat_mb = defaultdict(list)
    for r in selected:
        r["modernbert_strict"] = False
        if r["modernbert"]:
            by_cat_mb[r["category"]].append(r)

    strict_n = min(len(v) for v in by_cat_mb.values())
    assert strict_n == TARGET_PER_CLASS, f"Expected strict_n={TARGET_PER_CLASS}, got {strict_n}"
    for pool in by_cat_mb.values():
        for r in pool:
            r["modernbert_strict"] = True

    for r in selected:
        r.pop("_synth_family", None)
        r.pop("_excluded_benign", None)
    rng.shuffle(selected)

    # Strict verification assertions
    ids = [r["prompt_id"] for r in selected]
    assert len(set(ids)) == len(ids), "Duplicate prompt_id!"
    bin_counts = Counter(r["binary_label"] for r in selected)
    assert bin_counts["Safe"] == bin_counts["Unsafe"], f"Binary imbalance: {bin_counts}"
    for sp in ("train", "validation", "test"):
        sc = Counter(r["binary_label"] for r in selected if r["split"] == sp)
        assert sc["Safe"] == sc["Unsafe"], f"Split {sp} binary imbalance: {sc}"
    mb_cat_counts = Counter(r["category"] for r in selected if r["modernbert"])
    assert all(mb_cat_counts[c] == TARGET_PER_CLASS for c in CATEGORIES), mb_cat_counts

    avail = dict(report["available_by_class"])
    for cat in rare_classes:
        avail[cat] = len(existing_rare[cat]) + len(accepted[cat])
    new_safe_ids = {id(row) for row in new_safe}
    report.update(
        available_by_class={c: avail[c] for c in CATEGORIES},
        binary=dict(bin_counts),
        binary_total=len(selected),
        modernbert_total=sum(1 for r in selected if r["modernbert"]),
        strict_per_class=strict_n,
        llama_eval=sum(1 for r in selected if r["llama_eval"]),
        split=dict(Counter(r["split"] for r in selected)),
        rare_class_fix={
            "source_folder": str(args.new_folder),
            "original_typed_kept": {cat: len(existing_rare[cat]) for cat in rare_classes},
            "new_folder_added": added_counts,
            "plain_obfuscation_filtered": cleaned_obf_orig,
            "safe_hard_negative_added": sum(1 for r in selected if id(r) in new_safe_ids),
            "synthetic_added": {cat: 0 for cat in rare_classes},
        },
    )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.data_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            for r in selected:
                tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp_path.replace(args.data_dir / "master.jsonl")
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    rep_tmp = (args.data_dir / "report.json").with_suffix(".tmp.json")
    rep_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rep_tmp.replace(args.data_dir / "report.json")

    write_balance_workbook(args.workbook, selected, report)

    print("\n=== Updated report.json ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

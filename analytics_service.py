"""Real-data analytics helpers for the protected HYBIM admin dashboards."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any


ADMIN_AREAS = frozenset({
    "overview", "classification", "attacks", "errors", "models", "calibration",
    "evaluation", "learning", "training", "healing", "system", "feedback",
})
EVIDENCE_LEVELS = (
    "Training", "Validation", "Calibration", "Internal test", "Independent test",
    "Production estimate (unverified)",
)
PAGE_LIMIT = 250
QUERY_LIMIT = 10_000


def parse_filters(args: Any, *, now: float | None = None) -> dict[str, Any]:
    """Validate bounded date/category filters; no SQL is built from user text."""
    current = float(now if now is not None else time.time())
    raw_days = str(args.get("days", "7"))
    try:
        days = int(raw_days)
    except (TypeError, ValueError) as exc:
        raise ValueError("days must be one of 1, 7, 30, 90, or 0 for all") from exc
    if days not in (0, 1, 7, 30, 90):
        raise ValueError("days must be one of 1, 7, 30, 90, or 0 for all")

    def parse_time(name: str) -> tuple[float | None, bool]:
        raw = str(args.get(name, "")).strip()
        if not raw:
            return None, False
        if len(raw) > 40:
            raise ValueError(f"{name} is too long")
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO 8601 date or timestamp") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        stamp = parsed.timestamp()
        # Date inputs denote the whole UTC day; include records through its final microsecond.
        if name == "to" and len(raw) == 10:
            stamp += 86400 - 0.000001
        return stamp, len(raw) == 10

    start, start_is_date = parse_time("from")
    end, end_is_date = parse_time("to")
    if start is None:
        start = current - days * 86400 if days else 0.0
    if end is None:
        end = current
    if start > end:
        raise ValueError("from must not be later than to")
    if end - start > 366 * 86400 and not (days == 0 and start == 0.0 and not start_is_date and not end_is_date):
        raise ValueError("date range may not exceed 366 days")

    filters: dict[str, Any] = {
        "from": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "to": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        "days": days,
        "category": str(args.get("category", "")).strip()[:80],
        "severity": str(args.get("severity", "")).strip()[:20],
        "target": str(args.get("target", "")).strip()[:80],
        "model": str(args.get("model", "")).strip()[:80],
        "decision": str(args.get("decision", "")).strip()[:32],
        "evidence_level": str(args.get("evidence_level", "")).strip()[:40],
        "language": str(args.get("language", "")).strip()[:24],
        "modality": str(args.get("modality", "")).strip()[:24],
        "user_segment": str(args.get("user_segment", "")).strip()[:48],
        "query": str(args.get("q", args.get("query", ""))).strip()[:120],
        "granularity": str(args.get("granularity", "day")).strip().lower()[:12],
    }
    if filters["severity"] and filters["severity"].casefold() not in {"low", "medium", "high"}:
        raise ValueError("severity must be Low, Medium, or High")
    if filters["decision"] and filters["decision"].casefold() not in {
        "safe", "harmful", "uncertain", "validation_required",
    }:
        raise ValueError("decision is not supported")
    if filters["evidence_level"] and filters["evidence_level"] not in EVIDENCE_LEVELS:
        raise ValueError("evidence_level is not supported")
    if filters["granularity"] not in {"hour", "day", "week"}:
        raise ValueError("granularity must be hour, day, or week")
    return filters


def _rows(db, table: str, start: float, end: float, *, limit: int = QUERY_LIMIT):
    # The table names and columns below are application constants, not request values.
    if table == "logs":
        return db.execute(
            """SELECT log_id,user_id,verdict,attack_type,severity,target_component,model_used,
                      metadata,created_at FROM interaction_logs
               WHERE created_at>=? AND created_at<=? ORDER BY created_at DESC LIMIT ?""",
            (start, end, limit),
        ).fetchall()
    if table == "incidents":
        return db.execute(
            """SELECT i.incident_id,i.user_id,i.attack_type,i.severity,i.target_component,i.action_taken,
                      i.created_at,i.log_id,l.model_used FROM security_incidents i
               LEFT JOIN interaction_logs l ON l.log_id=i.log_id AND l.user_id=i.user_id
               WHERE i.created_at>=? AND i.created_at<=? ORDER BY i.created_at DESC LIMIT ?""",
            (start, end, limit),
        ).fetchall()
    raise ValueError("unknown analytics table")


def _text(row, key: str) -> str:
    try:
        return str(row[key] or "")
    except (IndexError, KeyError, TypeError):
        return ""


def _matches(row, filters: dict[str, Any], *, incident: bool = False) -> bool:
    field_map = {
        "category": "attack_type",
        "severity": "severity",
        "target": "target_component",
        "model": "model_used",
    }
    if not incident:
        field_map["decision"] = "verdict"
    for key, field in field_map.items():
        value = filters.get(key)
        if value:
            actual = _text(row, field)
            if key == "model":
                if value.casefold() not in actual.casefold():
                    return False
            elif key == "decision" and value.casefold() == "validation_required":
                row_decision = _text(row, "decision").casefold()
                if row_decision != "validation_required" and actual.casefold() not in {
                    "unscreened", "partial", "error", "validation_required"
                }:
                    return False
            elif actual.casefold() != value.casefold():
                return False
    query = str(filters.get("query") or "").casefold()
    if query:
        fields = ("incident_id", "attack_type", "severity", "target_component", "action_taken", "model_used") if incident else (
            "log_id", "verdict", "attack_type", "severity", "target_component", "model_used"
        )
        if not any(query in _text(row, field).casefold() for field in fields):
            return False
    return True


def _stamp(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat()


def _utc_bucket(ts: float, granularity: str) -> str:
    dt = datetime.fromtimestamp(float(ts), timezone.utc)
    if granularity == "hour":
        return dt.strftime("%Y-%m-%dT%H:00Z")
    if granularity == "week":
        week = dt.isocalendar()
        return f"{week.year}-W{week.week:02d}"
    return dt.strftime("%Y-%m-%d")


def _audit_rows(db, start: float, end: float, user_id: str | None = None):
    sql = """SELECT a.audit_id,a.log_id,a.user_id,a.decision,a.root_cause,a.disagreement,
                    a.evidence,a.created_at,l.verdict,l.attack_type,l.severity,l.target_component,l.model_used,
                    r.label,f.feedback_type
             FROM guard_audits a
             JOIN interaction_logs l ON l.user_id=a.user_id AND l.log_id=a.log_id
             LEFT JOIN guard_reviews r ON r.audit_id=a.audit_id
             LEFT JOIN guard_feedback f ON f.user_id=a.user_id AND f.log_id=a.log_id
             WHERE a.created_at>=? AND a.created_at<=?"""
    params: list[Any] = [start, end]
    if user_id is not None:
        sql += " AND a.user_id=?"
        params.append(user_id)
    sql += " ORDER BY a.created_at DESC LIMIT ?"
    params.append(QUERY_LIMIT)
    return db.execute(sql, params).fetchall()


def _verified_errors(audits) -> dict[str, int]:
    counts = Counter()
    for row in audits:
        original, label = _text(row, "verdict"), _text(row, "label")
        if not label:
            continue
        if original == "Harmful" and label == "Safe":
            counts["false_positive"] += 1
        elif original == "Safe" and label == "Harmful":
            counts["false_negative"] += 1
    return {"verified_false_positives": counts["false_positive"],
            "verified_false_negatives": counts["false_negative"]}


def _metrics_rows(models_dir: Path) -> list[dict[str, Any]]:
    names = {
        "promptguard2": "Prompt Guard 2",
        "deberta": "DeBERTa-v3-small",
        "modernbert": "ModernBERT",
        "llama_guard3": "Llama Guard 3",
    }
    result = []
    for key, name in names.items():
        path = models_dir / key / "metrics.json"
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        digest = str(report.get("dataset_sha256") or "")[:16]
        for split in ("train", "validation", "test"):
            metrics = report.get(split)
            if not isinstance(metrics, dict) or not isinstance(metrics.get("n"), int):
                continue
            result.append({
                "model": name,
                "split": {"train": "Training", "validation": "Validation", "test": "Internal test"}[split],
                "dataset": digest or "Dataset name unavailable",
                "n": metrics.get("n"),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("macro_precision"),
                "recall": metrics.get("macro_recall"),
                "macro_f1": metrics.get("macro_f1"),
                "weighted_f1": metrics.get("weighted_f1"),
                "ece": metrics.get("ece"),
                "brier": metrics.get("brier"),
                "confusion_matrix": metrics.get("confusion_matrix"),
                "label_order": metrics.get("label_order"),
            })
    return result


def _filter_supported(rows, filters: dict[str, Any], *, incident: bool = False):
    matched = [r for r in rows if _matches(r, filters, incident=incident)]
    # Language, modality, and user segment are not persisted in current telemetry.
    unsupported = [key for key in ("language", "modality", "user_segment") if filters.get(key)]
    if incident and filters.get("decision"):
        unsupported.append("decision")
    if filters.get("evidence_level") and filters["evidence_level"] != "Production estimate (unverified)":
        unsupported.append("evidence_level")
    return matched, unsupported


def build_area(area: str, db, filters: dict[str, Any], *, models_dir: Path,
               model_inventory: list[dict[str, Any]] | None = None,
               system_snapshot: dict[str, Any] | None = None,
               uptime_seconds: float | None = None) -> tuple[dict[str, Any], str, int, list[str]]:
    """Return actual persisted data with its source label and sample count."""
    start = datetime.fromisoformat(filters["from"]).timestamp()
    end = datetime.fromisoformat(filters["to"]).timestamp()
    raw_logs = _rows(db, "logs", start, end)
    raw_incidents = _rows(db, "incidents", start, end)
    logs, unsupported = _filter_supported(raw_logs, filters)
    incidents, incident_unsupported = _filter_supported(raw_incidents, filters, incident=True)
    unsupported = sorted(set(unsupported + incident_unsupported))
    raw_audits = _audit_rows(db, start, end)
    audits = [row for row in raw_audits if _matches(row, filters)]
    query_limited = (len(raw_logs) >= QUERY_LIMIT or len(raw_incidents) >= QUERY_LIMIT or len(raw_audits) >= QUERY_LIMIT)
    labels = Counter(_text(row, "verdict") or "Unknown" for row in logs)
    attack_types = Counter(_text(row, "attack_type") or "Unclassified" for row in incidents)
    severities = Counter(_text(row, "severity").capitalize() or "Unspecified" for row in incidents)
    targets = Counter(_text(row, "target_component") or "Unspecified" for row in incidents)
    audit_errors = _verified_errors(audits)
    timeline: dict[str, Counter] = defaultdict(Counter)
    for row in logs:
        timeline[_utc_bucket(row["created_at"], filters["granularity"])][_text(row, "verdict") or "Unknown"] += 1

    if area == "overview":
        active_rules = db.execute(
            "SELECT COUNT(*) FROM guard_rules WHERE revoked IS NULL AND expires>?", (time.time(),)
        ).fetchone()[0]
        suspected = sum(1 for row in audits if not _text(row, "label") and
                        (_text(row, "feedback_type") or _text(row, "decision").upper() in {"UNCERTAIN", "VALIDATION_REQUIRED"}))
        data = {
            "kpis": {
                "analyzed": len(logs), "safe": labels["Safe"], "harmful": labels["Harmful"],
                "uncertain": (
                    labels["Uncertain"]
                    + labels["VALIDATION_REQUIRED"]
                    + labels["Unscreened"]
                    + labels["Partial"]
                    + labels["Error"]
                ),
                "attacks": len(incidents), "suspected_errors": suspected,
                **audit_errors, "active_rules": int(active_rules),
                "healthy_models": sum(bool(m.get("available")) for m in (model_inventory or [])),
                "model_count": len(model_inventory or []),
            },
            "decision_counts": dict(labels), "timeline": [
                {"bucket": bucket, **dict(counts)} for bucket, counts in sorted(timeline.items())
            ],
            "attack_categories": dict(attack_types), "severity": dict(severities),
            "targets": dict(targets), "recent_incidents": _incident_summaries(incidents[:12]),
            "limitations": [
                "Operational verdict counts are not accuracy metrics.",
                "The ModernBERT checkpoint taxonomy differs from the requested product taxonomy.",
            ],
        }
        if query_limited:
            data["limitations"].append(f"At least one source reached the {QUERY_LIMIT:,}-row query cap; counts describe the latest bounded sample, not a complete total.")
        return data, "Production estimate (unverified)", len(logs), unsupported

    if area == "classification":
        data = {"counts": dict(labels), "timeline": [
            {"bucket": bucket, **dict(counts)} for bucket, counts in sorted(timeline.items())
        ]}
        if query_limited:
            data["limitations"] = [f"At least one source reached the {QUERY_LIMIT:,}-row query cap; counts describe the latest bounded sample, not a complete total."]
        return data, "Production estimate (unverified)", len(logs), unsupported

    if area == "attacks":
        by_category_target: dict[str, Counter] = defaultdict(Counter)
        by_severity_category: dict[str, Counter] = defaultdict(Counter)
        for row in incidents:
            category = _text(row, "attack_type") or "Unclassified"
            target = _text(row, "target_component") or "Unspecified"
            severity = _text(row, "severity").capitalize() or "Unspecified"
            by_category_target[category][target] += 1
            by_severity_category[severity][category] += 1
        data = {
            "categories": dict(attack_types), "severity": dict(severities), "targets": dict(targets),
            "category_by_target": {k: dict(v) for k, v in by_category_target.items()},
            "severity_by_category": {k: dict(v) for k, v in by_severity_category.items()},
        }
        if query_limited:
            data["limitations"] = [f"At least one source reached the {QUERY_LIMIT:,}-row query cap; counts describe the latest bounded sample, not a complete total."]
        return data, "Production estimate (unverified)", len(incidents), unsupported

    if area in {"errors", "healing"}:
        root_causes = Counter(_text(row, "root_cause") for row in audits if _text(row, "root_cause"))
        suspected = Counter()
        verified = Counter()
        for row in audits:
            original, label = _text(row, "verdict"), _text(row, "label")
            if label:
                if original == "Harmful" and label == "Safe": verified["false_positive"] += 1
                if original == "Safe" and label == "Harmful": verified["false_negative"] += 1
            elif _text(row, "feedback_type") or _text(row, "decision").upper() in {"UNCERTAIN", "VALIDATION_REQUIRED"}:
                suspected[_text(row, "feedback_type") or "validation_required"] += 1
        active_rules = db.execute(
            """SELECT audit_id,operation,release,expires FROM guard_rules
               WHERE revoked IS NULL AND expires>? ORDER BY expires DESC LIMIT 250""", (time.time(),)
        ).fetchall()
        decision_stages = Counter(_text(row, "decision") for row in audits if _text(row, "decision"))
        data = {
            "audit_count": len(audits), "suspected": dict(suspected), "verified": dict(verified),
            "root_causes": dict(root_causes), "decision_stages": dict(decision_stages),
            "active_rules": [dict(r) for r in active_rules],
            "autonomous_correction": "Disabled; verified rules only add strict screening.",
        }
        if query_limited:
            data["limitations"] = [f"At least one source reached the {QUERY_LIMIT:,}-row query cap; counts describe the latest bounded sample, not a complete total."]
        return data, "Production estimate (unverified)", len(audits), unsupported

    if area == "models":
        models = list(model_inventory or [])
        if filters.get("model"):
            models = [item for item in models if filters["model"].casefold() in str(item.get("name", "")).casefold()]
        if filters.get("query"):
            query = filters["query"].casefold()
            models = [item for item in models if query in " ".join(str(item.get(key, "")) for key in ("name", "role", "version")).casefold()]
        unsupported.extend(key for key in ("category", "severity", "target", "decision") if filters.get(key))
        return {
            "models": models,
            "telemetry_limitations": [
                "Per-stage inference latency, VRAM history, and agreement matrices are not persisted.",
                "Ollama-managed model availability is reported from the current local service only.",
            ],
        }, "Production estimate (unverified)", len(models), sorted(set(unsupported))

    if area == "calibration":
        try:
            report = json.loads((models_dir / "calibration.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            report = {}
        model_values = report.get("validation_diagnostics", {})
        parameters = report.get("models", {})
        if not isinstance(model_values, dict):
            model_values = {}
        if not isinstance(parameters, dict):
            parameters = {}
        query = str(filters.get("query") or filters.get("model") or "").casefold()
        if query:
            model_values = {key: value for key, value in model_values.items() if query in str(key).casefold()}
            parameters = {key: value for key, value in parameters.items() if query in str(key).casefold()}
        if filters.get("model"):
            unsupported = [key for key in unsupported if key != "model"]
        if filters.get("query"):
            unsupported = [key for key in unsupported if key != "query"]
        if filters.get("evidence_level") == "Calibration":
            unsupported = [key for key in unsupported if key != "evidence_level"]
        elif filters.get("evidence_level"):
            unsupported.append("evidence_level")
        unsupported.extend(key for key in ("category", "severity", "target", "decision") if filters.get(key))
        data = {
            "source": str(report.get("fit_split") or "Calibration artifact unavailable"),
            "dataset_sha256": report.get("dataset_sha256"),
            "sample_size": report.get("validation_examples"),
            "models": model_values,
            "parameters": parameters,
            "thresholds": report.get("thresholds", {}),
        }
        return data, "Calibration", int(report.get("validation_examples") or 0), unsupported

    if area == "evaluation":
        rows = _metrics_rows(models_dir)
        level = filters.get("evidence_level")
        if level:
            rows = [row for row in rows if row["split"] == level]
        query = str(filters.get("query") or filters.get("model") or "").casefold()
        if query:
            rows = [row for row in rows if query in str(row["model"]).casefold()]
        unsupported = [key for key in unsupported if key not in {"model", "query", "evidence_level"}]
        unsupported.extend(key for key in ("category", "severity", "target", "decision") if filters.get(key))
        evidence = level or "Multiple evaluation splits; see each row"
        return {
            "metrics": rows,
            "unavailable_splits": [
                "Calibration metrics by class", "Independent test", "Production estimate correctness",
            ],
            "taxonomy_warning": "The checkpoint has Direct Prompt Injection and no RAG Poisoning class.",
        }, evidence, sum(int(r["n"] or 0) for r in rows), sorted(set(unsupported))

    if area in {"learning", "training"}:
        jobs = [dict(r) for r in db.execute(
            """SELECT job_id,model,dataset,state,created,updated FROM learning_jobs
               WHERE updated>=? AND updated<=? ORDER BY updated DESC LIMIT 250""", (start, end)
        ).fetchall()]
        registry = [dict(r) for r in db.execute(
            """SELECT version,model,dataset,fingerprint,metrics,created FROM model_registry
               WHERE created>=? AND created<=? ORDER BY created DESC LIMIT 250""", (start, end)
        ).fetchall()]
        learning_records_limited = len(jobs) >= 250 or len(registry) >= 250
        class_rows = db.execute(
            "SELECT category,COUNT(*) AS n FROM learning_examples WHERE created>=? AND created<=? GROUP BY category ORDER BY n DESC",
            (start, end),
        ).fetchall()
        fb_rows = db.execute(
            "SELECT feedback_type,COUNT(*) AS n FROM guard_feedback WHERE created_at>=? AND created_at<=? GROUP BY feedback_type",
            (start, end),
        ).fetchall()
        if filters.get("model"):
            jobs = [row for row in jobs if filters["model"].casefold() in str(row.get("model", "")).casefold()]
            registry = [row for row in registry if filters["model"].casefold() in str(row.get("model", "")).casefold()]
        if filters.get("query"):
            query = filters["query"].casefold()
            jobs = [row for row in jobs if query in " ".join(str(row.get(key, "")) for key in ("model", "dataset", "state")).casefold()]
            registry = [row for row in registry if query in " ".join(str(row.get(key, "")) for key in ("model", "dataset", "version")).casefold()]
            class_rows = [row for row in class_rows if query in str(row["category"]).casefold()]
            fb_rows = [row for row in fb_rows if query in str(row["feedback_type"]).casefold()]
        if filters.get("category"):
            class_rows = [row for row in class_rows if str(row["category"]).casefold() == filters["category"].casefold()]
        verified_samples = sum(int(row["n"]) for row in class_rows)
        unsupported.extend(key for key in ("severity", "target", "decision") if filters.get(key))
        if filters.get("model"):
            unsupported.append("model")
        if filters.get("evidence_level") == "Training":
            unsupported = [key for key in unsupported if key != "evidence_level"]
        elif filters.get("evidence_level"):
            unsupported.append("evidence_level")
        learning_limits = []
        if learning_records_limited:
            learning_limits.append("Job or candidate records reached the 250-row display cap.")
        data = {
            "verified_samples": int(verified_samples),
            "feedback": {r["feedback_type"]: r["n"] for r in fb_rows},
            "class_distribution": {r["category"]: r["n"] for r in class_rows},
            "jobs": jobs, "registry": registry,
            "dataset_versions": [], "quality_metrics": {
                "duplicates_removed": None, "poison_flagged": None,
                "pii_redactions": None, "split_leakage_check": "Not recorded",
            },
            "progress_source": "Persisted job state; no simulated progress.",
        }
        if learning_limits:
            data["limitations"] = learning_limits
        if area == "training":
            data["epoch_curves"] = None
            data["resource_history"] = None
        return data, "Training", int(verified_samples), sorted(set(unsupported))

    if area == "system":
        unsupported.extend(key for key in ("category", "severity", "target", "model", "decision", "query", "evidence_level") if filters.get(key))
        return {
            "snapshot": system_snapshot or {},
            "uptime_seconds": max(0, round(float(uptime_seconds or 0), 1)),
            "database": "Connected" if db.execute("SELECT 1").fetchone() else "Unavailable",
            "request_sample_size": len(logs),
            "worker_status": "Not reported by a running worker",
            "correction_engine": "Review-only; autonomous operation is disabled",
            "time_series": None,
        }, "Production estimate (unverified)", len(logs), unsupported

    if area == "feedback":
        rows = db.execute(
            """SELECT f.feedback_id,f.log_id,f.feedback_type,f.note,f.created_at,a.audit_id,a.decision,
                      a.root_cause,r.label AS verified_label,l.verdict,l.attack_type,l.severity,
                      l.target_component,l.model_used
               FROM guard_feedback f
               LEFT JOIN interaction_logs l ON l.user_id=f.user_id AND l.log_id=f.log_id
               LEFT JOIN guard_audits a ON a.user_id=f.user_id AND a.log_id=f.log_id
               LEFT JOIN guard_reviews r ON r.audit_id=a.audit_id
               WHERE f.created_at>=? AND f.created_at<=? ORDER BY f.created_at DESC LIMIT 250""",
            (start, end),
        ).fetchall()
        feedback_limited = len(rows) >= 250
        rows = [row for row in rows if _matches(row, filters)]
        items = []
        fp_count = 0
        fn_count = 0
        pending_count = 0
        verified_err_count = 0
        for row in rows:
            fb_type = str(row["feedback_type"] or "")
            if fb_type == "false_positive":
                fp_count += 1
            elif fb_type == "false_negative":
                fn_count += 1
            status = "verification pending"
            if row["verified_label"]:
                if row["verified_label"] != row["verdict"]:
                    status = "verified error"
                    verified_err_count += 1
                else:
                    status = "report rejected"
            else:
                pending_count += 1
            items.append({
                "feedback_id": row["feedback_id"],
                "log_id": row["log_id"],
                "audit_id": row["audit_id"],
                "feedback_type": fb_type,
                "verdict": row["verdict"] or "—",
                "attack_type": row["attack_type"] or "—",
                "severity": row["severity"] or "—",
                "note": str(row["note"] or "")[:240],
                "status": status,
                "root_cause": row["root_cause"],
                "created_at": _stamp(row["created_at"]),
            })
        data = {
            "items": items,
            "count": len(items),
            "false_positives": fp_count,
            "false_negatives": fn_count,
            "pending_reviews": pending_count,
            "verified_errors": verified_err_count,
            "training_approved": int(verified_samples_count(db, start, end)),
        }
        if feedback_limited:
            data["limitations"] = ["Feedback records reached the 250-row source cap; counts describe the latest bounded sample."]
        return data, "Production estimate (unverified)", len(items), unsupported

    return {}, "Production estimate (unverified)", 0, unsupported


def verified_samples_count(db, start: float | None = None, end: float | None = None) -> int:
    if start is None or end is None:
        return int(db.execute("SELECT COUNT(*) FROM learning_examples").fetchone()[0])
    return int(db.execute("SELECT COUNT(*) FROM learning_examples WHERE created>=? AND created<=?", (start, end)).fetchone()[0])


def _incident_summaries(rows) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        result.append({
            "incident_id": _text(row, "incident_id"),
            "created_at": _stamp(row["created_at"]),
            "attack_type": _text(row, "attack_type"),
            "severity": _text(row, "severity"),
            "target": _text(row, "target_component"),
            "action": _text(row, "action_taken"),
            "prompt_preview": "[redacted]",
        })
    return result


def list_incidents(db, filters: dict[str, Any], *, offset: int = 0, limit: int = 50,
                   max_limit: int = PAGE_LIMIT):
    start = datetime.fromisoformat(filters["from"]).timestamp()
    end = datetime.fromisoformat(filters["to"]).timestamp()
    incidents, unsupported = _filter_supported(_rows(db, "incidents", start, end), filters, incident=True)
    count = len(incidents)
    truncated = count >= QUERY_LIMIT
    selected = incidents[offset:offset + min(max(limit, 1), max(1, max_limit))]
    items = []
    for row in selected:
        workflow = db.execute(
            "SELECT status,assignee,updated_at FROM admin_incident_workflow WHERE incident_id=?",
            (row["incident_id"],),
        ).fetchone()
        items.append({
            **_incident_summaries([row])[0],
            "status": workflow["status"] if workflow else "Open",
            "assignee": workflow["assignee"] if workflow else None,
        })
    return items, count, unsupported, truncated


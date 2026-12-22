"""Account-scoped activity summaries. Never select prompt previews or generated text."""
from bisect import bisect_right
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def decision_for(report):
    """Keep review and incomplete checks distinct from screened, safe input."""
    verdict = report.get("verdict")
    if verdict in {"Unscreened", "Partial", "Error"}:
        return "unavailable"
    if (report.get("review_required") or report.get("clarification_needed")
            or report.get("internal_decision") == "Uncertain" or verdict == "Uncertain"):
        return "unavailable" if report.get("degraded") or report.get("truncated") else "review"
    if report.get("blocked"):
        return "blocked"
    if verdict == "Harmful":
        return "review"
    return "safe" if verdict == "Safe" else "unavailable"


def category_for(value, decision):
    if decision == "safe":
        return "No risk detected"
    if decision == "unavailable":
        return "Incomplete inspection"
    signal = str(value or "").lower()
    if any(word in signal for word in ("privacy", "data", "pii", "leak", "secret", "disclosure")):
        return "Sensitive information"
    if any(word in signal for word in ("prompt", "instruction", "jailbreak", "injection")):
        return "Suspicious instructions"
    if any(word in signal for word in ("obfuscat", "encod", "hidden")):
        return "Hidden content"
    return "Potentially unsafe content" if decision == "blocked" else "Needs clarification"


def _window(args):
    zone = args.get("zone") or ""
    try:
        tz = ZoneInfo(zone) if zone else None
    except (ZoneInfoNotFoundError, ValueError, OSError):
        tz = None  # Local Windows installations may only have the OS time zone.
    today = datetime.now(tz).date()
    end = date.fromisoformat(args["to"]) if args.get("to") else today
    start = date.fromisoformat(args["from"]) if args.get("from") else end - timedelta(days=6)
    duration = (end - start).days + 1
    if not 1 <= duration <= 366 or start.year < 1971 or end.year > 9998:
        raise ValueError("Invalid date range")
    first = datetime.combine(start, time.min, tzinfo=tz)
    if duration == 1:
        # Equal time intervals also work on 23- and 25-hour days.
        a, b = first.timestamp(), (first + timedelta(days=1)).timestamp()
        return [a + (b - a) * i / 12 for i in range(13)]
    return [(first + timedelta(days=i)).timestamp() for i in range(duration + 1)]


# JSON projection keeps the size of a result row independent of the original input.
# The fallback handles history saved before file counts and decision tags were recorded.
_EVENTS = """
WITH records AS (
    SELECT log_id, created_at, verdict, attack_type,
           CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END AS m
    FROM interaction_logs WHERE user_id=? AND created_at>=? AND created_at<?
)
SELECT log_id, created_at, verdict, attack_type,
       json_extract(m, '$._decision') AS decision,
       json_extract(m, '$._source') AS source,
       coalesce(json_extract(m, '$._blocked'),
                (SELECT action_taken='blocked' FROM security_incidents AS i
                 WHERE i.user_id=? AND i.log_id=records.log_id LIMIT 1)) AS blocked,
       coalesce(json_extract(m, '$._file_checks'),
                (SELECT count(*) FROM json_each(m, '$._extracted_sources') AS s
                 WHERE s.type='object' AND json_extract(s.value, '$.source_type') IN ('image','document'))) AS files,
       json_extract(m, '$.stage4_output_safety.blocked') AS withheld,
       json_extract(m, '$._response_checked') AS response_checked
FROM records ORDER BY created_at DESC, log_id DESC
"""


def overview(db, user_id, args):
    edges = _window(args)
    start, end = edges[0], edges[-1]
    source = args.get("source", "")
    decision = args.get("decision", "")
    mode = args.get("mode", "dashboard")
    page = int(args.get("page", 1))
    size = {"activity": 15, "sandbox": 5, "alerts": 12, "dashboard": 6}.get(mode)
    if (not size or page < 1 or page > 10000000 or source not in {"", "sandbox", "chat", "files"}
            or decision not in {"", "safe", "review", "blocked", "unavailable"}):
        raise ValueError("Invalid filter")
    query = str(args.get("q") or "")[:100].strip().lower()
    start_index = (page - 1) * size
    history = []
    total = 0
    timeline = [dict(at=int(t * 1000), safe=0, blocked=0, review=0, prompts=0, usage=0,
                     files=0, responses=0) for t in edges[:-1]]
    if mode == "alerts":
        # Alerts also include the last six days if the user changes the dashboard range.
        start = 0
    if mode == "sandbox":
        start, source = 0, "sandbox"
    for row in db.execute(_EVENTS, (user_id, start, end, user_id)):
        status = row["decision"]
        if status not in {"safe", "blocked", "review", "unavailable"}:
            status = decision_for({"verdict": row["verdict"], "blocked": row["blocked"]})
        count = row["files"] if isinstance(row["files"], int) and row["files"] >= 0 else 0
        sandbox = row["source"] == "Guard Sandbox"
        checked = bool(row["response_checked"]) or row["withheld"] is not None
        if mode == "dashboard":
            bucket = timeline[bisect_right(edges, row["created_at"]) - 1]
            bucket["usage"] += 1
            bucket["files"] += count
            bucket["responses"] += int(checked)
            if status != "unavailable":
                bucket[status] += 1
                bucket["prompts"] += 1
        if mode == "alerts" and status not in {"blocked", "review"} and not row["withheld"]:
            continue
        if decision and status != decision:
            continue
        if source == "sandbox" and not sandbox or source == "chat" and sandbox or source == "files" and not count:
            continue
        name = "Guard Sandbox" if sandbox else "Chat"
        category = category_for(row["attack_type"], status)
        if query and query not in f"{name} {category} {status} {'file' if count else 'prompt'}".lower():
            continue
        total += 1
        if start_index < total <= start_index + size:
            history.append(dict(
                id=row["log_id"], created_at=int(row["created_at"] * 1000),
                source=name, decision=status, category=category, files=count,
                response="withheld" if row["withheld"] else ("checked" if checked else None),
            ))
        if mode == "alerts" and total >= size:
            break
    if history:
        reported = {r[0] for r in db.execute(
            "SELECT DISTINCT log_id FROM guard_feedback WHERE user_id=? AND log_id IN ("
            + ",".join("?" for _ in history) + ")", (user_id, *(r["id"] for r in history))
        )}
        for item in history:
            item["reported"] = item["id"] in reported
    result = dict(history=history, page=page, size=size, total=total)
    if mode == "dashboard":
        counts = {key: sum(item[key] for item in timeline)
                  for key in ("safe", "review", "blocked", "prompts", "files", "responses", "usage")}
        counts["chats"] = db.execute("SELECT count(*) FROM user_chats WHERE user_id=?", (user_id,)).fetchone()[0]
        result.update(timeline=timeline, counts=counts)
    return result


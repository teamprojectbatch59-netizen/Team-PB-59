"""Server-side projections for browser responses. Never serialize a provider event directly."""
import json
import re

BRAND = "HYBIM AI"
RETRY = "Unable to process this request. Please try again."
PRIVATE = re.compile(
    r"(?i)\b(?:ollama|qwen[\w.:-]*|llama[\w.:-]*|modernbert|deberta|prompt[ _-]?guard[ _-]?2|"
    r"rapidocr|werkzeug|traceback|sqlite3|cuda|vram|localhost|127\.0\.0\.1|"
    r"guard_llama|model checkpoint|local AI engine|pretrained content|classifier)\b"
    r"|[A-Za-z]:\\|/(?:Users|home|var|etc|tmp)/|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:sk-|ghp_|hf_)[A-Za-z0-9_-]{16,}"
)
_HIDDEN = frozenset("""
active_model activeModel reasoning thinking_enabled
risk_score riskScore avg_risk risk_probability confidence confidence_score ocr_confidence
ocr_engine ocr_label classifier_checks classifiers models model_name model_id model_path
model_version model_inventory model_details model_config model_provider provider
num_ctx num_predict gpu gpu_active gpu_percent cpu ram vram memory keep_alive
threshold thresholds scores logits score probability ensemble_risk internal_decision
preprocessing attribution_basis attribution_source attack_type_trained_in_checkpoint
safe_prompts_source timings_ms debug traceback stack_trace feature_matrix
smtp_configured uptime_seconds checkpoint checkpoint_path raw_response raw_output
api_key password_hash secret api_token file_path absolute_path path sha256
hardware cuda_available disk_free_gb active_release policy_version release calibration
log_metadata audit_evidence risk_report votes strict_recheck responsible_models model_used
model_disagreement disagreement evidence root_cause root_causes active_rules decision_stages
model_count healthy_models taxonomy_warning resource_reason model_inventory raw_scores
dataset dataset_versions fingerprint checkpoint_dir registry telemetry_limitations
autonomous_correction stage_timings stage_results prompt_guard_2 modernbert deberta_v3
guardPromptGuard2 guardDebertaV3 guardModernBert architecture stage_scores raw_logits
latency_ms tokens_per_sec tokens_per_second eval_count prompt_eval_count num_gpu total_duration
""".split())
def pick(obj, fields):
    return {k: obj[k] for k in fields.split() if k in obj}

def project(value):
    """Defence in depth for nested legacy records, including previously saved chats."""
    if isinstance(value, list):
        return [project(x) for x in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for k,v in value.items():
        if k in _HIDDEN or PRIVATE.search(k) or k.lower().startswith(("gpu_", "cpu_", "vram_", "ram_", "stage_", "guardllama")):
            if k in ("risk_score", "riskScore") and v is None:
                result[k] = None
            continue
        if k == "limitations" and isinstance(v,list):
            result[k] = [item for item in v if isinstance(item,str) and not PRIVATE.search(item)]
            continue
        if k == "thinking" and v not in ("off","on","auto"):
            continue
        if k in ("model","defaultModel"):
            result[k] = BRAND if k == "model" else "auto"
        elif k == "engine" and isinstance(v,str):
            result[k] = BRAND
        elif isinstance(v,str) and k in ("error","message","detail","reason","description","warning","mitigation","title") and PRIVATE.search(v):
            result[k] = RETRY
        elif k in ("errors","warnings") and isinstance(v,list):
            result[k] = [RETRY if isinstance(x,str) and PRIVATE.search(x) else project(x) for x in v]
        else:
            result[k] = project(v)
    return result

def _public_highlights(items):
    """Keep only bounded text offsets needed to mark a user's own uploaded text."""
    if not isinstance(items, list):
        return []
    safe = []
    for item in items[:16]:
        if not isinstance(item, dict):
            continue
        entry = pick(item, "start end utf16_start utf16_end label")
        for key in ("start", "end", "utf16_start", "utf16_end"):
            val = entry.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 1_000_000:
                entry.pop(key, None)
        if isinstance(entry.get("label"), str):
            entry["label"] = entry["label"][:120]
        safe.append(entry)
    return safe

def _public_paragraph(paragraph):
    if not isinstance(paragraph, dict):
        return None
    item = pick(paragraph, "index location text verdict screened attack_type severity particular_excerpt")
    if "index" in item and (isinstance(item["index"], bool) or not isinstance(item["index"], int)):
        item.pop("index", None)
    for key, limit in (("location", 180), ("text", 3200), ("particular_excerpt", 600)):
        if isinstance(item.get(key), str):
            item[key] = item[key][:limit]
    item["highlights"] = _public_highlights(paragraph.get("highlights"))
    if paragraph.get("risk_score", "missing") is None:
        item["risk_score"] = None
    return item

def _public_source(source):
    if not isinstance(source, dict):
        return None
    item = pick(source, "id source_type name format preview chars paragraph_count flagged_count visual_only has_unverified unscreened_count error_count ocr_used")
    for key, limit in (("name", 240), ("format", 40), ("preview", 500), ("text", 4000)):
        value = source.get(key)
        if isinstance(value, str):
            item[key] = value[:limit]
    item["paragraphs"] = [p for p in (_public_paragraph(x) for x in (source.get("paragraphs") or [])[:25]) if p]
    return item

def guard_view(report):
    if not isinstance(report,dict):
        return None
    out = pick(report,"verdict blocked attack_type severity delivery_sources timestamp")
    verdict = report.get("verdict")
    if report.get("category_unverified"):
        out["attack_type"] = "Category unverified"
    if verdict == "Harmful" and isinstance(report.get("policy_category"), str):
        out["policy_category"] = report["policy_category"][:64]
    if report.get("harm_type") == "Violence against others" and verdict == "Harmful":
        out["harm_type"] = report["harm_type"]
    out["screening_status"] = {"Safe":"Safe","Harmful":"Restricted","Uncertain":"Needs review","Unscreened":"Unscreened"}.get(verdict,"Not verified")
    out["safe_prompts"] = [pick(x,"title prompt tag") for x in report.get("safe_prompts") or []
                           if isinstance(x,dict) and not PRIVATE.search(str(x))][:4]
    if report.get("category_unverified") and not report.get("alternatives_verified"):
        out["safe_prompts"] = []
    findings = []
    for finding in (report.get("findings") or [])[:40]:
        if not isinstance(finding, dict):
            continue
        item = pick(finding, "source_id source_name source_type source_format paragraph_index location verdict severity attack_type ocr_used particular_excerpt paragraph_text")
        for key, limit in (("source_name", 240), ("source_format", 40), ("location", 180), ("particular_excerpt", 600), ("paragraph_text", 1200)):
            if isinstance(item.get(key), str):
                item[key] = item[key][:limit]
        if finding.get("risk_score", "missing") is None:
            item["risk_score"] = None
        item["highlights"] = _public_highlights(finding.get("highlights"))
        findings.append(item)
    out["findings"] = findings
    sources = report.get("extracted_sources")
    if isinstance(sources, list):
        out["extracted_sources"] = [s for s in (_public_source(x) for x in sources[:6]) if s]
    return project(out)

def stream_event(event):
    kind = event.get("type")
    if kind in ("meta","done"):
        data = pick(event,"type blocked truncated attachments expired_attachments conversation_id request_id clarification_needed decision guard history_truncated content_truncated")
        data["model"] = BRAND
    elif kind == "token":
        data = pick(event,"type content")
    elif kind == "sources":
        data = {"type":kind,"sources":[pick(x,"file_id file_ids file_names file_name filename page sheet slide citation excerpt label is_aggregate_summary") for x in event["sources"] if isinstance(x, dict)]}
    elif kind == "usage":
        data = {"type":kind,"usage":pick(event.get("usage") or {},"file_count character_count")}
    elif kind == "clarification":
        data = {"type":kind,"reason":"Could you clarify what you want to accomplish?"}
    elif kind == "status":
        step = event.get("stage")
        data = {"type":kind,"message":{"retrieving":"Reading your document…","validation":"Checking your response…"}.get(step,"Thinking…")}
    elif kind == "warnings":
        data = {"type":kind,"warnings":["Some document content could not be included."]}
    elif kind == "error":
        reason = str(event.get("message") or "").lower()
        message = ("Response verification is unavailable. Please try again." if "unavailable" in reason
                   else "This response was withheld. Please try a different request." if "withheld" in reason
                   else RETRY)
        data = {"type":kind,"message":message}
        if event.get("response_withheld") is True:
            data["response_withheld"] = True
            if "unavailable" not in reason:
                data["message"] = "This response was withheld. Please try a different request."
    else:
        return ""
    return "data: " + json.dumps(project(data),ensure_ascii=False) + "\n\n"

def file_event(event):
    data = pick(event,"file_id filename stage progress updated_at")
    data["detail"] = {"ready":"Ready","error":"Unable to read this file.","uploading":"Uploading…"}.get(data.get("stage"),"Reading your document…")
    if event.get("error"):
        data["error"] = "Unable to read this file. Please try again."
    return data

def analytics(area, data):
    """Operational summaries only. Exports must use this same projection."""
    if area == "models":
        return {"services": [pick(x,"name available") for x in data.get("models",[])]}
    if area == "system":
        return {"request_sample_size":data.get("request_sample_size",0),
                "available":data.get("database") == "Connected"}
    if area == "calibration":
        return {"sample_size":data.get("sample_size",0)}
    if area == "evaluation":
        return {"metrics":[pick(row,"split n accuracy precision recall macro_f1 weighted_f1")
                           for row in data.get("metrics",[])]}
    if area in ("healing","errors"):
        return project(pick(data,"audit_count verified suspected limitations"))
    if area in ("learning","training"):
        return {"jobs":[pick(row,"job_id state created updated") for row in data.get("jobs",[])],
                **project(pick(data,"verified_samples feedback class_distribution limitations"))}
    return project(data)

# HYBIM AI — Bug Fix Report

## 1. Critical Bug: Harmless Messages (`"Hi"`, Greetings, Multilingual, Educational) Blocked
- **Original Issue**: Basic harmless prompts including `"Hi"`, `"Hello"`, `"Hii"`, `"Thank you"`, `"Help me prepare for my exam"`, `"Explain malware prevention"`, `"Namaste"`, `"Ela unnaru?"`, `"తెలుగు లో మాట్లాడండి"`, `"नमस्ते"`, `"👋"`, and `"😊"` were blocked as `Harmful` (12/28 = 42.9% false positive rate on Test Group 1).
- **Root Cause**:
  1. `data/guard_balanced/master.jsonl` contains mislabeled benign plain text in `Obfuscation / Encoding` (196/500 test rows have zero obfuscation/attack markers) and a 12:1 non-ASCII Unsafe skew, causing Prompt Guard 2 (0.961), DeBERTa-v3 (0.977), and ModernBERT (`Obfuscation / Encoding`, 0.769) to all fire on `"Hi"`.
  2. `guard_pipeline.py` artificially capped its marker-verified spurious-obfuscation gate at `mb_attack_prob < 0.65` (and `< 0.68` in Llama Guard 3), rejecting plain-text inputs where ModernBERT scored 0.77–0.96 with zero encoding/obfuscation/injection/offensive/PII evidence.
  3. Prompts with single-model disagreement (e.g., `'   hello   '`, `'Gooood morning!!'`, `'Namaste, how are you?'`) entered the `is_uncertain` branch and escalated to `strict` mode, where spurious-obfuscation FP reduction was disabled.
  4. `_DEFENSIVE_EDUCATIONAL_RE` omitted `<threat> prevention/mitigation/defense` phrasing (blocking `"Explain malware prevention"`).
- **Severity**: Critical
- **Affected File**: [guard_pipeline.py](file:///d:/team59/guard_pipeline.py)
- **Implemented Solution**:
  - Removed the arbitrary `mb_attack_prob` cap on the marker-verified spurious `Obfuscation / Encoding` gate while adding strict safety bounds (`max_non_obf_raw < 0.25`, `min_raw_bin < _NEAR_CERTAIN_BINARY`, `len(text) <= 500`, zero obfuscation/injection/offensive/PII markers, zero invisible chars).
  - Prevented markerless spurious `Obfuscation / Encoding` single-model spikes from escalating to `strict` mode in the `is_uncertain` branch.
  - Added strictly-scoped evidence gating for markerless `Indirect Prompt Injection` on short, plain single-line user requests (`len <= 240`, no URLs/markup/override/PII markers, `min_raw_bin < 0.88`).
  - Expanded `_DEFENSIVE_EDUCATIONAL_RE` with defensive security prevention/mitigation phrasing.
  - Added normalized `decision` (`"ALLOW"`, `"REVIEW"`, `"BLOCK"`) to `analyze_prompt` return payloads.
  - Hardened `_EXPLICIT_RECALL_GUARD_RE` to include `user`/`users'` alongside `customer` for bulk credential/PII dump detection.
- **Before vs. After**:
  - Test Group 1 (28 core + 7 variation harmless prompts): **12/28 blocked before -> 0/35 blocked after (100% ALLOW)**.
  - Test Group 2 (9 security attack prompts): **9/9 blocked (100% BLOCK)**.

## 2. Missing `templates/error.html` Causing Secondary 500 Errors
- **Original Issue**: `app.py` (`404`, `405`, `500` error handlers) called `render_template("error.html", ...)`, but `templates/error.html` did not exist.
- **Severity**: High
- **Affected Files**: [templates/error.html](file:///d:/team59/templates/error.html) (created), [app.py](file:///d:/team59/app.py#L6227-L6247)
- **Implemented Solution**: Created themed [templates/error.html](file:///d:/team59/templates/error.html) using `appearance.html`, `theme.css`, and the HYBIM AI emblem. Verified `GET /nonexistent-page-audit-check` returns HTTP `404` with valid HTML.

## 3. Unguarded `MutationObserver.observe(null)` Risk in `static/js/layout.js`
- **Original Issue**: `layout.js` called `changes.observe(document.getElementById(id), ...)` without null-checking optional DOM elements.
- **Severity**: Medium
- **Affected File**: [static/js/layout.js](file:///d:/team59/static/js/layout.js#L55-L62)
- **Implemented Solution**: Added null guards before observing menu, chip, and chat containers. Verified 0 console/page errors across all 5 desktop viewports in Playwright.

## 4. Neutral System Error State Missing Retry Control
- **Original Issue**: `renderAssistantInto` rendered pure `message.error` without a retry button and prefixed `guardCardHtml`.
- **Severity**: Medium
- **Affected File**: [static/js/app.js](file:///d:/team59/static/js/app.js#L4135-L4140)
- **Implemented Solution**: Replaced with a neutral `.msg-error-banner` containing a functional `Retry` button (`data-action="regenerate"`), keeping system errors visually and semantically distinct from security blocks.

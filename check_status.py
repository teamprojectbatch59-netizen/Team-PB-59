#!/usr/bin/env python3
with open(r"app.py", "r", encoding="utf-8-sig") as f:
    content = f.read()

checks = {
    "clarification_needed": "clarification_needed" in content,
    "generate_clarification": "generate_clarification" in content,
    "QWEN_VISION_MODEL": "QWEN_VISION_MODEL" in content,
    "qwen_vision_model": "qwen_vision_model" in content.lower(),
    "auto_retrain": "auto" in content.lower() and "retrain" in content.lower(),
    "champion_challenger": "champion" in content.lower() and "challenger" in content.lower(),
    "root_cause_analysis": "root_cause" in content.lower() and "auto" in content.lower(),
}

for check, result in checks.items():
    print(f"{check}: {'OK' if result else 'MISSING'}")
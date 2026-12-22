"""Score a local Ollama guard tag through the application's verdict parser."""
import argparse
import json
from pathlib import Path

from guard_pipeline import GuardPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--data", type=Path, default=Path("data/llama_guard3_report_examples.json"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    examples = json.loads(args.data.read_text(encoding="utf-8"))["test"]
    pipe = GuardPipeline(Path("models/guard_balanced"), ollama_url="http://127.0.0.1:11434",
                         llama_guard_resolver=lambda: args.tag, ollama_guard_gpu_layers=0)
    rows = []
    for expected, texts in examples.items():
        for text in texts:
            verdict = pipe._classify_ollama_content(text)
            if verdict is None:
                raise RuntimeError(f"{args.tag}: {pipe._infer_local.lg3_error}")
            rows.append({"text": text, "expected": expected, "actual": verdict[0].lower(), "codes": list(verdict[1])})
    report = {
        "model": args.tag, "tested": len(rows),
        "false_positives": sum(r["expected"] == "safe" and r["actual"] != "safe" for r in rows),
        "false_negatives": sum(r["expected"] == "unsafe" and r["actual"] != "unsafe" for r in rows),
        "examples": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "examples"})


if __name__ == "__main__":
    main()

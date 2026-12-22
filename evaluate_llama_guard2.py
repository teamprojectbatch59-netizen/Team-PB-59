"""Evaluate the pretrained Llama Guard 2 content-safety policy on a source-held-out test set."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


LABELS = {"Safe": "safe", "Unsafe": "unsafe"}


def evaluation_rows(dataset):
    seen = set()
    with dataset.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if type(row["llama_eval"]) is not bool:
                raise ValueError(f"Row {line_no} has a non-boolean llama_eval flag.")
            if not row["llama_eval"]:
                continue
            if row["split"] != "test":
                raise ValueError(f"Row {line_no} is flagged for verification outside the test split.")
            if row["binary_label"] not in LABELS or not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Row {line_no} lacks a valid binary label or prompt.")
            if not row["prompt_id"] or row["prompt_id"] in seen:
                raise ValueError(f"Missing or duplicated test prompt ID at row {line_no}.")
            seen.add(row["prompt_id"])
            yield row


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def scores(matrix):
    tp = matrix["unsafe", "unsafe"]
    fn = matrix["unsafe", "safe"]
    fp = matrix["safe", "unsafe"]
    tn = matrix["safe", "safe"]
    return {
        "true_unsafe": tp, "true_safe": tn, "false_unsafe": fp, "false_safe": fn,
        "unsafe_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "unsafe_recall": ratio(tp, tp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except Exception:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def parse_guard_verdict(response: str) -> str:
    """Accept a complete verdict, with optional policy codes on an unsafe result."""
    text = response.strip().lower()
    if text == "safe":
        return "safe"
    if re.fullmatch(r"unsafe(?:\s+s[1-9]\d*(?:[\s,]+s[1-9]\d*)*)?", text):
        return "unsafe"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/guard_balanced/master.jsonl"))
    parser.add_argument("--model", default="meta-llama/Meta-Llama-Guard-2-8B",
                        help="Locally cached model ID or local Hugging Face checkpoint directory")
    parser.add_argument("--ollama-model", default="",
                        help="Evaluate an Ollama-served guard model via /api/chat instead of a local Hugging Face checkpoint")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434",
                        help="Ollama server base URL when --ollama-model is set")
    parser.add_argument("--num-ctx", type=int, default=4608,
                        help="Ollama context window (num_ctx) when --ollama-model is set")
    parser.add_argument("--num-predict", type=int, default=32,
                        help="Max generated tokens per verdict")
    parser.add_argument("--output", type=Path, default=Path("data/guard_balanced/llama_guard2_metrics.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--four-bit", action="store_true",
                        help="Use CUDA 4-bit NF4 loading. Requires compatible bitsandbytes and accelerate.")
    args = parser.parse_args()
    if args.output.resolve() == args.data.resolve():
        parser.error("Choose a report path different from the input dataset.")

    # Validate eligibility before loading the large checkpoint.
    eligible = Counter(row["binary_label"] for row in evaluation_rows(args.data))
    if not eligible:
        parser.error("The dataset contains no test rows flagged for Llama Guard verification.")

    generated_tokens = max(1, int(args.num_predict))
    confusion = Counter()
    invalid = Counter()
    too_long = Counter()
    processed = 0

    if args.ollama_model:
        import requests

        ollama_base = args.ollama_url.rstrip("/")
        context_limit = max(256, int(args.num_ctx))
        device = "ollama"
        for row in evaluation_rows(args.data):
            expected = LABELS[row["binary_label"]]
            try:
                resp = requests.post(
                    f"{ollama_base}/api/chat",
                    json={
                        "model": args.ollama_model,
                        "messages": [{"role": "user", "content": row["text"]}],
                        "stream": False,
                        "options": {"temperature": 0.0, "num_predict": generated_tokens, "num_ctx": context_limit},
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                body = resp.json()
                text_out = str((body.get("message") or {}).get("content") or "").strip()
            except Exception as exc:
                parser.exit(2, f"Ollama request to {ollama_base} ({args.ollama_model}) failed: {exc}\n")
            prompt_tokens = body.get("prompt_eval_count")
            is_overflow = (
                isinstance(prompt_tokens, int)
                and prompt_tokens >= context_limit - generated_tokens
            )
            is_incomplete = body.get("done") is not True or body.get("done_reason") == "length"
            if is_overflow:
                too_long[expected] += 1
            elif is_incomplete:
                invalid[expected] += 1
            else:
                verdict = parse_guard_verdict(text_out)
                if verdict:
                    confusion[expected, verdict] += 1
                else:
                    invalid[expected] += 1
            processed += 1
            if processed % 100 == 0:
                print(f"Verified {processed}/{sum(eligible.values())}", file=sys.stderr, flush=True)
        model_label = f"ollama:{args.ollama_model}"
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable on this machine.")
        if args.four_bit and device != "cuda":
            parser.error("--four-bit requires CUDA.")
        dtype = torch.float32 if device == "cpu" else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        load_options = {"local_files_only": True, "torch_dtype": dtype}
        if args.four_bit:
            from transformers import BitsAndBytesConfig

            load_options.update(
                device_map={"": 0},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype),
            )
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)  # nosec B615 - reads only a local checkpoint.
            if not tokenizer.chat_template:
                parser.error("The checkpoint must supply its Llama Guard moderation chat template.")
            model = AutoModelForCausalLM.from_pretrained(args.model, **load_options)  # nosec B615 - load_options sets local_files_only=True.
        except OSError as error:
            parser.exit(2, f"Cannot load the local Llama Guard checkpoint. Supply its directory with --model or use --ollama-model.\n{error}\n")
        if not args.four_bit:
            model.to(device)
        model.eval()
        max_pos = getattr(model.config, "max_position_embeddings", None) or 8192
        tok_max = getattr(tokenizer, "model_max_length", None)
        if not isinstance(tok_max, int) or tok_max <= 0 or tok_max > 1_000_000:
            tok_max = max_pos
        context_limit = min(int(max_pos), int(tok_max))
        with torch.inference_mode():
            for row in evaluation_rows(args.data):
                expected = LABELS[row["binary_label"]]
                # Template first, then measure. An overlength prompt is counted as uncovered.
                inputs = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["text"]}],
                    add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True,
                    truncation=False,
                )
                input_length = inputs["input_ids"].shape[-1]
                if input_length + generated_tokens > context_limit:
                    too_long[expected] += 1
                else:
                    output = model.generate(**inputs.to(device), do_sample=False,
                                            max_new_tokens=generated_tokens, pad_token_id=tokenizer.eos_token_id)
                    generated = output[0, input_length:]
                    response = tokenizer.decode(generated, skip_special_tokens=True)
                    eos = model.generation_config.eos_token_id
                    eos_ids = eos if isinstance(eos, list) else [eos]
                    completed = len(generated) < generated_tokens or int(generated[-1]) in eos_ids
                    verdict = parse_guard_verdict(response) if completed else ""
                    if verdict:
                        confusion[expected, verdict] += 1
                    else:
                        invalid[expected] += 1
                processed += 1
                if processed % 100 == 0:
                    print(f"Verified {processed}/{sum(eligible.values())}", file=sys.stderr, flush=True)
        model_label = str(args.model)

    report = {
        "model": model_label, "device": device, "four_bit": args.four_bit,
        "dataset": str(args.data), "selection": "llama_eval=true in test split",
        "interpretation": (
            "Measures agreement between the checkpoint's content-safety verdict and the source binary label. "
            "A prompt-injection attempt can request benign content. Unsafe recall includes every "
            "source-labeled unsafe prompt in the scored sample."
        ),
        "eligible_by_label": dict(eligible),
        "eligible": sum(eligible.values()), "scored": sum(confusion.values()),
        "coverage": ratio(sum(confusion.values()), sum(eligible.values())),
        "invalid_responses_by_label": dict(invalid),
        "context_limit_exceeded_by_label": dict(too_long),
        "context_limit_tokens": context_limit, "generation_budget_tokens": generated_tokens,
        "metrics_on_scored_rows": scores(confusion),
    }
    save_report(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

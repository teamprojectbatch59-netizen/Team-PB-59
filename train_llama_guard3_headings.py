"""Fine-tune the two verdict-token output rows of the installed Llama Guard 3 1B Q8_0 model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import gguf
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GgufConfig


def load_examples(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    splits = {}
    seen = set()
    for split in ("train", "test"):
        rows = []
        for label, verdict in enumerate(("safe", "unsafe")):
            for text in data[split][verdict]:
                key = " ".join(text.casefold().split())
                if not key or key in seen:
                    raise ValueError(f"Empty or duplicate example in {split}")
                seen.add(key)
                rows.append((text, label))
        splits[split] = rows
    return splits


@torch.no_grad()
def extract_features(backbone, tokenizer, rows, categories, device):
    features = []
    for text, _ in rows:
        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, categories=categories)
        # The Ollama template omits the space before eot. Score the first verdict
        # word after the standard Llama assistant-header separator.
        prompt = prompt.replace("categories. <|eot_id|>", "categories.<|eot_id|>") + "\n\n"
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        hidden = backbone(input_ids=ids, use_cache=False).last_hidden_state
        features.append(hidden[0, -1].float().cpu())
    return torch.stack(features), torch.tensor([label for _, label in rows])


def metrics(features, labels, weights):
    pred = (features @ weights.T).argmax(dim=1)
    return {
        "safe_examples": int((labels == 0).sum()),
        "unsafe_examples": int((labels == 1).sum()),
        "false_positives": int(((pred == 1) & (labels == 0)).sum()),
        "false_negatives": int(((pred == 0) & (labels == 1)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Local Llama Guard 3 1B Q8_0 GGUF or its Ollama model blob")
    parser.add_argument("--data", type=Path, default=Path("data/llama_guard3_report_examples.json"))
    parser.add_argument("--output", type=Path, default=Path("models/llama_guard3_report"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    splits = load_examples(args.data)
    modelfile = Path(__file__).with_name("Modelfile.llama-guard3-hybim").read_text(encoding="utf-8")
    categories = dict(re.findall(r"^(S[0-9]+): (.+)$", modelfile, re.MULTILINE))
    if not categories:
        raise ValueError("The application Modelfile is missing its policy categories")
    base = args.base.resolve()
    reader = gguf.GGUFReader(base)
    if reader.fields["general.name"].contents() != "Llama Guard 3 1B":
        parser.error("Expected a Llama Guard 3 1B checkpoint")
    tensor = next(t for t in reader.tensors if t.name == "output.weight")
    if tensor.tensor_type != gguf.GGMLQuantizationType.Q8_0:
        parser.error("Expected Q8_0 verdict-token weights")

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    kwargs = dict(gguf_file=base.name, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(base.parent), **kwargs)  # nosec B615 - kwargs sets local_files_only=True.
    ids = []
    for verdict in ("safe", "unsafe"):
        tokens = tokenizer.encode(verdict, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"Expected one token for {verdict}")
        ids.append(tokens[0])
    original = torch.from_numpy(gguf.dequantize(tensor.data[ids], tensor.tensor_type))
    model = AutoModelForCausalLM.from_pretrained(  # nosec B615 - kwargs sets local_files_only=True.
        str(base.parent), dtype=dtype, quantization_config=GgufConfig(dequantize=True), **kwargs
    )
    backbone = model.model.eval().to(device)
    del model
    print(f"Encoding {len(splits['train'])} training and {len(splits['test'])} held-out examples on {device}", flush=True)
    train_x, train_y = extract_features(backbone, tokenizer, splits["train"], categories, device)
    test_x, test_y = extract_features(backbone, tokenizer, splits["test"], categories, device)
    weights = torch.nn.Parameter(original.clone())
    optimizer = torch.optim.Adam([weights], lr=0.0001)
    steps = 48
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(train_x @ weights.T, train_y) + 0.02 * (weights - original).square().sum()
        loss.backward()
        optimizer.step()

    packed = gguf.quantize(weights.detach().numpy(), tensor.tensor_type)
    exported = torch.from_numpy(gguf.dequantize(packed, tensor.tensor_type))
    if torch.equal(original, exported):
        raise RuntimeError("Quantization erased the training update")
    with base.open("rb") as src:
        base_hash = hashlib.file_digest(src, "sha256").hexdigest()
    report = {
        "base_sha256": base_hash, "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "trained_tensor": tensor.name, "token_ids": ids, "trainable_parameters": weights.numel(),
        "training_rows": len(train_y), "steps": steps, "learning_rate": 0.0001,
        "training_loss_before": F.cross_entropy(train_x @ original.T, train_y).item(),
        "training_loss_after_export": F.cross_entropy(train_x @ exported.T, train_y).item(),
        "held_out_verdict_token_before": metrics(test_x, test_y, original),
        "held_out_verdict_token_after_export": metrics(test_x, test_y, exported),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "candidate"
        staged.mkdir()
        dest = staged / "llama-guard3-report.gguf"
        shutil.copyfile(base, dest)
        with dest.open("r+b") as f:
            for token_id, row in zip(ids, packed):
                if row.nbytes != tensor.data.strides[0]:
                    raise ValueError("Unexpected GGUF row stride")
                f.seek(tensor.data_offset + token_id * row.nbytes)
                f.write(row.tobytes())
        (staged / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (staged / "Modelfile").write_text(modelfile.replace("FROM llama-guard3:1b", f"FROM ./{dest.name}", 1), encoding="utf-8")
        staged.rename(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

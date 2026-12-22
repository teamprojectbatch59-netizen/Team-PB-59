"""Offline drill-downs for the saved classifier histories."""
import csv
import json
import math
import re
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1180px;padding:4vw;background:#f5f7fb;color:#162439;
font:16px/1.55 system-ui,sans-serif}a{color:#13569b;text-underline-offset:4px}h1{line-height:1.1;
font-size:clamp(30px,4vw,52px);letter-spacing:-.04em}h2{margin-top:36px}p{color:#465970}
section,figure{background:white;padding:20px;border:1px solid #dde5ef;border-radius:16px;margin:16px 0;
overflow:auto}img{display:block;width:100%;height:auto}table{border-collapse:collapse;width:100%;
font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e6edf5}
td:first-child,th:first-child{text-align:left}th{color:#53667b;font-size:14px}tr:hover{background:#eff6ff}
nav{display:flex;gap:12px;flex-wrap:wrap}nav a{padding:10px 16px;border-radius:10px;background:#153456;
color:white;text-decoration:none}nav a:hover{background:#195b91}small{font-weight:700;letter-spacing:.1em;color:#12635e}

html{background:linear-gradient(145deg,#d9edff,#f6f9ff 44%,#eee6ff);min-height:100%}
body{background:transparent}
h1{color:#193d85}h2{color:#6538ac}small{color:#00695f}
th{background:#e4eeff;color:#1c509f}
section,figure{border-top:4px solid #4575e6;box-shadow:0 8px 28px #2347770d}
section:nth-of-type(even){border-top-color:#8751d7}
a{color:#1c52b5;font-weight:600}
a[download]{display:inline-block;background:#007568;color:white;padding:9px 16px;border-radius:8px;text-decoration:none}
tbody td:nth-child(2){color:#1652ac}tbody td:nth-child(3){color:#007568}tbody td:nth-child(4){color:#7139ba}
"""

def page(folder, title, body, back="../index.html"):
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>{STYLE}</style><body><small>HYBIM AI &nbsp; / &nbsp; CLASSIFICATION</small>
<p><a href="{back}">← Back to report</a></p><h1>{escape(title)}</h1>{body}</body></html>""", encoding="utf8")


def table(headers, rows):
    return "<section><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in headers) + (
        "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row)
        + "</tr>" for row in rows) + "</tbody></table></section>")


def _is_valid_number(val) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt_pct(val) -> str:
    return f"{float(val):.2%}" if _is_valid_number(val) else "N/A"


def _fmt_float(val, digits: int = 5) -> str:
    return f"{float(val):.{digits}f}" if _is_valid_number(val) else "N/A"


def _fmt_int(val) -> str:
    return f"{int(val):,}" if _is_valid_number(val) else "N/A"


def _normalize_epoch_block(record: dict, default_labels: list[str]) -> dict:
    """Normalize both nested ('validation' dict) and flat (train_promptguard2) epoch records."""
    nested = record.get("validation")
    src = nested if isinstance(nested, dict) else record
    return {
        "n": src.get("n", record.get("n")),
        "train_loss": src.get("train_loss", record.get("train_loss")),
        "accuracy": src.get("accuracy", record.get("val_accuracy")),
        "macro_precision": src.get("macro_precision", record.get("val_macro_precision")),
        "macro_recall": src.get("macro_recall", record.get("val_macro_recall")),
        "macro_f1": src.get("macro_f1", record.get("val_macro_f1")),
        "attack_recall": src.get("attack_recall", record.get("attack_recall")),
        "false_positive_rate": src.get("false_positive_rate", record.get("false_positive_rate")),
        "per_class": src.get("per_class") if isinstance(src.get("per_class"), dict) else {},
        "confusion_matrix": src.get("confusion_matrix") if isinstance(src.get("confusion_matrix"), list) else None,
        "label_order": src.get("label_order") if isinstance(src.get("label_order"), list) else default_labels,
    }


def export(folder, rows):
    folder.mkdir(exist_ok=True, parents=True)
    if not rows:
        (folder / "metrics.csv").write_text("", encoding="utf8")
        return ""
    with (folder / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return '<a href="metrics.csv" download>Download metrics CSV</a>'


def image(path, label):
    return f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{escape(label)}"></a></figure>'


def matrix(folder, name, block):
    raw_cm = block.get("confusion_matrix")
    labels = block.get("label_order") or []
    if not isinstance(raw_cm, list) or not labels:
        return False
    cm = np.array(raw_cm)
    n = len(labels)
    if cm.shape != (n, n):
        return False
    fig, ax = plt.subplots(figsize=(12, 10) if n > 2 else (7, 5), layout="constrained")
    ax.imshow(np.log1p(cm), cmap="Blues", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(n), labels, rotation=40 if n > 2 else 0, ha="right" if n > 2 else "center")
    ax.set_yticks(range(n), labels)
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha="center", va="center",
                color="white" if np.log1p(val) > .6*np.log1p(cm.max()) else "#20334a")
    ax.set(title=name, xlabel="Predicted label  ·  Counts shown with logarithmic shading", ylabel="Actual label")
    fig.savefig(folder / "confusion.png", dpi=155)
    plt.close(fig)
    return True


def class_plot(folder, title, rows, best):
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = [r["epoch"] for r in rows]
    if _is_valid_number(best):
        ax.axvline(best, color="#748399", linestyle=":", label="Selected epoch")
    has_any = False
    for key, color, marker in zip(("precision","recall","f1"), ("#2563eb","#008571","#da6b19"), ("o","s","^")):
        ys = [100.0 * float(r[key]) if _is_valid_number(r.get(key)) else np.nan for r in rows]
        if any(np.isfinite(ys)):
            has_any = True
        ax.plot(x, ys, color=color, label=key.title(), lw=2, marker=marker)
    if not has_any:
        ax.text(0.5, 0.5, "Per-epoch class metrics unavailable", ha="center", va="center", transform=ax.transAxes, color="#64748b")
    ax.set_xticks(x)
    ax.set(title=title, xlabel="Epoch", ylabel="Validation score (%)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5,-.15), frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(folder / "validation.png", dpi=160)
    plt.close(fig)


def classifier(root, title, data):
    dest = root / "epochs"
    best = data["best_epoch"]
    labels = data["test"]["label_order"]
    history = [(r["epoch"], _normalize_epoch_block(r, labels)) for r in data["history"]]
    scores = ("precision", "recall", "f1")
    metrics = ("accuracy","macro_precision","macro_recall","macro_f1","attack_recall","false_positive_rate")
    overview, lines, classes = [], [], []
    for ep, block in history:
        folder = dest / f"epoch-{ep:02}"
        per_class = block.get("per_class") or {}
        rows = [
            dict(label=label, **(per_class[label] if isinstance(per_class.get(label), dict) else {"precision": None, "recall": None, "f1": None, "support": None}))
            for label in labels
        ]
        has_per_class = any(isinstance(per_class.get(label), dict) for label in labels)
        link = export(folder, rows if has_per_class else [])
        name = f"{title} · Epoch {ep}"
        has_cm = matrix(folder, name, block)
        summary_line = (
            f'<p>Validation on {_fmt_int(block.get("n"))} examples · '
            f'Training loss {_fmt_float(block.get("train_loss"))} · '
            f'Accuracy {_fmt_pct(block.get("accuracy"))} · '
            f'Macro F1 {_fmt_pct(block.get("macro_f1"))}</p>'
        )
        class_table_html = (
            table(
                ["Class", "Precision", "Recall", "F1", "Support"],
                [[escape(row["label"]), *[_fmt_pct(row.get(k)) for k in scores], _fmt_int(row.get("support"))] for row in rows],
            )
            if has_per_class
            else "<p>Per-class validation breakdown was not recorded for this epoch.</p>"
        )
        cm_html = image("confusion.png", name) if has_cm else "<p>Per-epoch confusion matrix was not recorded for this epoch.</p>"
        page(folder, name, summary_line + link + class_table_html + cm_html)
        overview.append(dict(
            epoch=ep,
            selected=ep==best,
            train_loss=block.get("train_loss"),
            **{k: block.get(k) for k in metrics},
        ))
        lines.append([
            f'<a href="{folder.name}/index.html">Epoch {ep}</a>' + (" ★" if ep==best else ""),
            _fmt_float(block.get("train_loss")),
            *[_fmt_pct(block.get(k)) for k in metrics],
        ])
    for label in labels:
        folder = root / "classes" / re.sub("[^a-z0-9]+","_",label.lower()).strip("_")
        rows = []
        for ep, block in history:
            pc = (block.get("per_class") or {}).get(label)
            if isinstance(pc, dict):
                rows.append(dict(epoch=ep, **pc))
            else:
                rows.append(dict(epoch=ep, precision=None, recall=None, f1=None, support=None))
        link = export(folder, rows)
        name = title + " · " + label
        class_plot(folder, name, rows, best)
        test = (data["test"].get("per_class") or {}).get(label, {})
        page(folder, name, f'<p>Selected epoch {best} · Test F1 {_fmt_pct(test.get("f1"))} on {_fmt_int(test.get("support"))} examples</p>'
             + link + image("validation.png", name) + table(["Split","Precision","Recall","F1","Support"],
             [[f'Epoch {row["epoch"]}' if "epoch" in row else "Test", *[_fmt_pct(row.get(k)) for k in scores],
               _fmt_int(row.get("support"))] for row in rows+[test]]), "../../epochs/index.html")
        classes.append([f'<a href="../classes/{folder.name}/index.html">{escape(label)}</a>',
                        *[_fmt_pct(row.get("f1")) for row in rows], _fmt_pct(test.get("f1"))])
    page(dest, title + " · Epoch history", f"<p>★ Selected epoch {best}. Open an epoch for its validation confusion matrix or a class for its learning curves.</p>"
         + export(dest, overview) + table(["Validation","Train loss","Accuracy","Macro P","Macro R","Macro F1","Typed attack recall","False positive rate"],lines)
         + "<h2>F1 by class</h2>" + table(["Class", *[f"Epoch {ep}" for ep,_ in history],"Test"],classes)
         + image("../01_training_validation_curves.png", "Training and validation curves"))


def llama(root, paths):
    dest = root / "training"
    runs = []
    for i, path in enumerate(paths, 1):
        data = json.loads(path.read_text(encoding="utf8"))
        for stage in ("before", "after_export"):
            runs.append(dict(run=path.parent.name, phase=stage, steps=data["steps"],
                             training_rows=data["training_rows"], loss=data["training_loss_"+stage],
                             **data["held_out_verdict_token_"+stage]))
    link = export(dest, runs)
    fig, ax = plt.subplots(figsize=(9,4),layout="constrained")
    x = np.arange(len(paths))
    for i, phase in enumerate(["Before","After export"]):
        bars = ax.bar(x+(i-.5)*.35,[r["loss"] for r in runs[i::2]],.35,label=phase,color=["#2563eb","#008571"][i])
        ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set_xticks(x,[f'Run {i+1} · {r["steps"]} steps' for i,r in enumerate(runs[::2])])
    ax.set(ylabel="Training loss", title="Llama Guard 3 · Training loss by run")
    ax.margins(y=.25)
    ax.legend(loc="upper left")
    fig.savefig(dest / "loss.png",dpi=160)
    plt.close(fig)
    page(dest, "Llama Guard 3 · Training runs",
         "<p>Only step counts and measurements before training and after export were recorded. The runs used different training sets. FP and FN count errors on held-out verdict tokens.</p>"
         + link + image("loss.png","Training loss before and after export")
         + table(["Run","Phase","Steps per run","Training rows","Loss","Safe","Unsafe","FP","FN"],
                 [[r["run"],r["phase"].replace("_"," "),r["steps"],r["training_rows"],f'{r["loss"]:.5f}',
                   r["safe_examples"],r["unsafe_examples"],r["false_positives"],r["false_negatives"]] for r in runs]))


def add_links(folder, links):
    path = folder / "index.html"
    text = path.read_text(encoding="utf8")
    marker = "<!-- training details -->"
    block = marker + '<section><h2>Training detail</h2><p>' + " &nbsp; · &nbsp; ".join(
        f'<a href="{url}">{title}</a>' for url,title in links) + "</p></section>" + marker
    if marker in text:
        before, _, after = text.split(marker)
        text = before + block + after
    else:
        text = text.replace("<main>", "<main>" + block, 1)
    path.write_text(text, encoding="utf8")


def generate(out, models):
    links = []
    for key, name in [("promptguard2","Prompt Guard 2"),("deberta","DeBERTa-v3"),("modernbert","ModernBERT")]:
        path = models / key / "metrics.json"
        if not path.exists() or not (out/key/"index.html").exists():
            continue
        data = json.loads(path.read_text(encoding="utf8"))
        if not data.get("test") or not data.get("history") or not data.get("best_epoch"):
            continue
        classifier(out/key, name, data)
        add_links(out/key, [("epochs/index.html","Epochs, class curves and confusion matrices")])
        links.append((key+"/epochs/index.html", name+" epochs"))
    paths = sorted(models.parent.glob("llama_guard3_report*/training.json"))
    if paths and (out/"llama_guard_3/index.html").exists():
        llama(out/"llama_guard_3",paths)
        add_links(out/"llama_guard_3",[("training/index.html","Training steps and before/after measurements")])
        links.append(("llama_guard_3/training/index.html","Llama Guard 3 steps"))
    if links:
        add_links(out,links)


if __name__ == "__main__":
    generate(Path("outputs/visualizations"), Path("models/guard_balanced"))


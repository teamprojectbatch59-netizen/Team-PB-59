"""Build the offline index and supporting figures for visualize_guard_results.py."""

import codecs
from html import escape
import json
import os
from pathlib import Path
import re
import stat
from statistics import median
from string import Template
from urllib.parse import quote

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from guard_pipeline import _checkpoint_dir


ROOT = Path(__file__).resolve().parent
TEAL, BLUE, AMBER = "#087568", "#315d97", "#b65a2e"
STAGES = {
    "prompt_guard_2": "Prompt Guard 2",
    "deberta_v3": "DeBERTa",
    "modernbert": "ModernBERT",
    "llama_guard_3": "Llama Guard 3",
}
PROGRESS = re.compile(
    r"Epoch (\d+)/\d+ \[Train\]:[^\n]*?\|\s*(\d+)/(\d+) \[[^\]]*?\blr=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def url(path, out):
    try:
        relative = os.path.relpath(path.resolve(), out.resolve())
    except ValueError:  # Windows paths on different drives
        return path.resolve().as_uri()
    return quote(Path(relative).as_posix(), safe="/")


def link(path, out, title):
    return f'<a href="{escape(url(path, out), quote=True)}">{escape(title)}</a>'


def figure(path, out, title):
    src = escape(url(path, out), quote=True)
    caption = escape(title)
    return (f'<figure><a href="{src}"><img loading="lazy" src="{src}" alt="{caption}"></a>'
            f'<figcaption>{link(path, out, title)}</figcaption></figure>')


def table(headers, rows):
    headings = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row)
                   + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def selection_chart(run, destination):
    history = run.get("history", [])
    criteria = run.get("selection", [])
    if not history or not criteria or criteria[0] != "max (macro_f1 - 0.15 * false_positive_rate)":
        return False
    epochs = [row["epoch"] for row in history]
    scores = []
    for row in history:
        val = row.get("validation")
        if isinstance(val, dict):
            f1 = val.get("macro_f1")
            fpr = val.get("false_positive_rate")
        else:
            f1 = row.get("val_macro_f1")
            fpr = row.get("false_positive_rate")
        if f1 is None or fpr is None:
            return False
        scores.append(float(f1) - 0.15 * float(fpr))
    best = run.get("best_epoch")
    labels = [f"Epoch {ep}" + ("  ·  selected" if ep == best else "") for ep in epochs]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    bars = ax.barh(labels, scores, color=[TEAL if ep == best else "#a2b6cc" for ep in epochs])
    ax.bar_label(bars, labels=[f"{value:.5f}" for value in scores], padding=6)
    ax.set_xlim(min(0, min(scores)), max(1, max(scores)) * 1.12)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.18)
    ax.set_title("Prompt Guard 2 · validation checkpoint selection", loc="left", fontweight="bold")
    ax.set_xlabel("Selection score = macro F1 − 0.15 × false-positive rate")
    fig.savefig(destination, dpi=160, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)
    return True


def model_flow(out):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.subplots_adjust(left=.015, right=.985, bottom=.025, top=.98)
    ax.set(xlim=(0, 12), ylim=(0, 7))
    ax.axis("off")

    def node(x, y, title, detail, color):
        ax.add_patch(FancyBboxPatch((x, y), 3.35, 1.12, boxstyle="round,pad=0.05,rounding_size=0.10",
                                    facecolor="#f7f9fb", edgecolor=color, linewidth=1.5))
        ax.text(x+.15, y+.78, title, color=color, weight="bold", fontsize=12)
        ax.text(x+.15, y+.43, detail, color="#273446", va="center", fontsize=10)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#586578", lw=1.5, mutation_scale=14))

    node(.15, 5.3, "Request sources", "Prompt, files, image OCR\nand knowledge-base excerpts", BLUE)
    node(4.3, 5.3, "Input screening", "Normalize text, check rules\nand recognize routine prompts", BLUE)
    node(8.45, 5.3, "Local classifiers", "Prompt Guard 2 + DeBERTa\nModernBERT when indicated", TEAL)
    node(8.45, 3.05, "Content check", "Optional Llama Guard 3\nthrough Ollama", TEAL)
    node(4.3, 3.05, "Screening decision", "Combine available evidence\nusing configured sensitivity", BLUE)
    node(.15, 3.05, "Blocked", "Return findings, source spans\nand optional mitigation", AMBER)
    node(4.3, .6, "Allowed", "Route text or images to the\nselected Ollama chat model", TEAL)
    node(8.45, .6, "Response stream", "Stream the final answer\nwithout private reasoning", TEAL)
    arrow(3.57, 5.86, 4.22, 5.86)
    arrow(7.72, 5.86, 8.37, 5.86)
    arrow(10.12, 5.23, 10.12, 4.25)
    arrow(8.38, 3.61, 7.72, 3.61)
    arrow(6.0, 5.23, 6.0, 4.25)
    ax.text(5.85, 4.72, "Rule decision", ha="right", va="center", fontsize=9)
    arrow(8.6, 5.23, 7.4, 4.24)
    arrow(4.22, 3.61, 3.57, 3.61)
    arrow(5.98, 2.97, 5.98, 1.8)
    arrow(7.72, 1.16, 8.38, 1.16)
    path = out / "model_request_flow.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return figure(path, out, "Request sources, optional guard stages, blocking and local response generation")


def ollama_models():
    store = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
    rows = []
    for manifest in sorted((store / "manifests").glob("*/*/*/*")):
        if not manifest.is_file():
            continue
        try:
            digest = read_json(manifest)["config"]["digest"]
            if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                continue
            cfg = read_json(store / "blobs" / digest.replace(":", "-"))
            rows.append((f"{manifest.parent.name}:{manifest.name}", cfg.get("model_family", "—"),
                         cfg.get("model_type", "—"), cfg.get("file_type", "—")))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    if not rows:
        return "<p>No local Ollama model manifests were found on the report host.</p>"
    return table(("Installed model", "Family", "Parameter size", "Quantization"), rows)


def log_series(path):
    """Read each tqdm display at its reported batch, including PowerShell-wrapped lines."""
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    content = raw.decode(encoding, errors="replace").replace("\r", "\n")
    points = {}
    for epoch, batch, total, rate in PROGRESS.findall(content):
        if int(total):
            try:
                points[int(epoch) - 1 + int(batch) / int(total)] = float(rate)
            except ValueError:
                continue
    return sorted(points.items())


def learning_rates(out, runs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    configured = []
    for _, label, color, run in runs:
        lr = run.get("learning_rate")
        if lr is None:
            continue
        try:
            configured.append((label.split("\n")[0], color, float(lr)))
        except (TypeError, ValueError):
            continue
    ax = axes[0]
    if configured:
        labels, colors, values = zip(*configured)
        bars = ax.barh(labels, values, color=colors, height=0.46)
        ax.bar_label(bars, labels=[f"{v:.0e}" if float(f"{v:.0e}") == v else f"{v:g}" for v in values], padding=5)
        ax.set_xlim(0, max(values) * 1.28 or 1)
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, "No recorded settings", ha="center", transform=ax.transAxes)
    ax.set_title("Saved checkpoint configurations", loc="left")
    ax.set_xlabel("Configured learning rate")
    ax = axes[1]
    shown = []
    for path in sorted(ROOT.glob("train_80_10_10*.log")):
        points = log_series(path)
        if points:
            xs, ys = zip(*points)
            ax.step(xs, ys, where="post", linewidth=2, label=path.stem)
            shown.append(path)
    if shown:
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No logged observations", ha="center", transform=ax.transAxes)
    ax.set_title("Earlier Prompt Guard 2 training logs", loc="left")
    ax.set_xlabel("Completed epochs (reported batch progress)")
    ax.set_ylabel("Logged learning rate")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    filename = out / "07_learning_rates.png"
    fig.savefig(filename, dpi=160)
    plt.close(fig)
    sources = ", ".join(link(path, out, path.name) for path in shown)
    return (figure(filename, out, "Configured learning rates and observed training traces")
            + (f'<p class="source">Earlier log files · {sources}</p>' if shown else ""))


def _cascade_metrics(run):
    safe_n = int(run.get("safe_count") or 0)
    atk_n = int(run.get("attack_count") or 0)
    fp = int(run.get("false_positives") or 0)
    fn = int(run.get("missed_attacks") or 0)
    tn = max(0, safe_n - fp)
    tp = max(0, atk_n - fn)
    total = safe_n + atk_n
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "false_positive_rate": fpr,
    }


CLASSIFIER_PARAMETERS = [
    ("Prompt Guard 2", "Llama-Prompt-Guard-2-86M", "278.81M (278,810,882)", "192.77M (69.1%)", "85.45M (30.6%)", "0.59M (0.2%)", "86.04M (trainable)", "12 / 12 / 768 / 3072", "251,000", "512 (256)", "2 (Safe / Unsafe)"),
    ("DeBERTa-v3", "deberta-v3-small", "141.90M (141,896,450)", "98.38M (69.3%)", "42.92M (30.2%)", "0.59M (0.4%)", "43.52M (non-emb)", "6 / 12 / 768 / 3072", "128,100", "512 (256)", "2 (Safe / Unsafe)"),
    ("ModernBERT", "ModernBERT-base", "149.61M (149,614,092)", "38.68M (25.9%)", "110.33M (73.7%)", "0.60M (0.4%)", "110.93M (non-emb)", "22 / 12 / 768 / 1152", "50,368", "8,192 (256)", "12 (Safe + 11 attacks)"),
    ("Llama Guard 3", "Llama Guard 3 1B (Q8_0)", "1.24B tied / 1.50B GGUF", "262.67M", "973.15M", "262.67M (untied out)", "4,096 (tuned rows)", "16 / 32Q:8KV / 2048 / 8192", "128,256", "131,072 (4,608)", "safe/unsafe + S1–S14"),
]


def cascade(out, reports):
    lg3_runs = sorted(reports.glob("guard_cascade_lg3_*.json"))
    path = lg3_runs[-1] if lg3_runs else (reports / "guard_cascade_4stage_lg3.json")
    if not path.is_file():
        return "<p>No four-stage evaluation was found in the selected reports directory.</p>"
    run = read_json(path)
    calls = run["stages_by_label"]
    safe = [calls.get("Safe", {}).get(k, 0) for k in STAGES]
    unsafe = [calls.get("Unsafe", {}).get(k, 0) for k in STAGES]
    n = run["safe_count"] + run["attack_count"]
    served = safe[-1] + unsafe[-1]
    model = run.get("checkpoints", {}).get("llama_guard_3") or run.get("requested_llama_guard_3") or "Unspecified"
    fig, ax = plt.subplots(figsize=(10.5, 3.6), layout="constrained")
    y = np.arange(len(STAGES))
    ax.barh(y, safe, height=0.52, color=BLUE, label="Safe-labeled prompts")
    ax.barh(y, unsafe, height=0.52, left=safe, color=TEAL, label="Unsafe-labeled prompts")
    for i, (s, u) in enumerate(zip(safe, unsafe)):
        ax.text(s + u + n * 0.012, i, f"{s+u:,}", va="center", fontweight="bold")
    ax.set(yticks=y, yticklabels=list(STAGES.values()), xlabel="Prompts with a stage result", xlim=(0, max(n, 1)*1.12))
    ax.invert_yaxis()
    ax.set_title("Stage coverage in the four-stage sample", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    chart = out / "08_llama_guard_3_coverage.png"
    fig.savefig(chart, dpi=160)
    plt.close(fig)
    fmt_pct = lambda val: f"{val:.2%}" if val is not None else "—"
    bm_primary = _cascade_metrics(run)
    samples = [
        ("4-Stage (LG3 FP-Reduced)", f"{n:,}", fmt_pct(bm_primary["accuracy"]), fmt_pct(bm_primary["precision"]),
         fmt_pct(bm_primary["recall"]), fmt_pct(bm_primary["f1_score"]), fmt_pct(bm_primary["false_positive_rate"]),
         bm_primary["fn"], bm_primary["fp"], f"{served:,} stage results"),
    ]
    sources = [link(path, out, path.name)]
    for fname, label in (
        ("guard_cascade_verified_current.json", "4-Stage (LG3 Verified, Dec 17)"),
        ("guard_cascade_verified_updated.json", "4-Stage (LG3 Live, Dec 21)"),
        ("guard_cascade_verified_fp_reduced.json", "4-Stage (FP-Red. Live, Dec 21)"),
        ("guard_cascade_verified_baseline.json", "4-Stage (Baseline, Dec 17)"),
    ):
        fpath = reports / fname
        if fpath.is_file():
            rdata = read_json(fpath)
            bm = _cascade_metrics(rdata)
            samples.append((label, f"{bm['total']:,}", fmt_pct(bm["accuracy"]), fmt_pct(bm["precision"]),
                            fmt_pct(bm["recall"]), fmt_pct(bm["f1_score"]), fmt_pct(bm["false_positive_rate"]),
                            bm["fn"], bm["fp"], "Active" if rdata.get("llama_guard_3_active") else "Disabled"))
            sources.append(link(fpath, out, fpath.name))
    results = table(("Evaluation", "Prompts", "Accuracy", "Precision", "Recall", "F1-Score",
                     "False positive rate", "Missed (FN)", "False pos. (FP)", "Llama Guard 3"), samples)
    fw_chart = out / "09_full_framework_metrics.png"
    fw_html = figure(fw_chart, out, "Full 4-stage framework vs. individual classifiers: Accuracy, Recall, F1-Score & FPR") if fw_chart.is_file() else ""
    return (f'<p>The four-stage run used <code>{escape(model)}</code>. Llama Guard 3 returned a stage result '
            f'for <strong>{served:,} of {n:,}</strong> prompts ({safe[-1]:,} safe-labeled and {unsafe[-1]:,} '
            f'unsafe-labeled). It used pretrained weights with 4,096 tuned verdict-head rows.</p>'
            + figure(chart, out, "Four-stage coverage by ground-truth safety label")
            + fw_html
            + '<h3>End-to-end cascade outcomes</h3><p>Each row scores the final blocking decision of the full 4-stage framework (Accuracy, Precision, Recall, F1-Score, FPR).</p>' + results
            + '<p class="source">Evaluation files · ' + " · ".join(sources) + "</p>")


def size_label(size):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024


def file_tree(root, index):
    def directory(parent):
        items = []
        total = 0
        for path in sorted(parent.iterdir(), key=lambda p: p.name.casefold()):
            if path == index:
                continue
            info = path.lstat()
            name = escape(path.name)
            if path.is_symlink() or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                items.append(f'<li>{name} <small>linked path</small></li>')
            elif path.is_dir():
                if path.name.startswith(".") or path.name in {"__pycache__", "uploads", "node_modules"}:
                    items.append(f'<li>{name}/ <small>contents omitted</small></li>')
                    continue
                children, subtotal = directory(path)
                total += subtotal
                items.append(f'<li><details><summary>{name}/ <small>{size_label(subtotal)}</small></summary>'
                             f'{children}</details></li>')
            else:
                total += info.st_size
                items.append(f'<li>{name} <small>{size_label(info.st_size)}</small></li>')
        return '<ul class="tree">' + "".join(items) + "</ul>", total

    tree, total = directory(root)
    return f'<details open class="tree-root"><summary>{escape(root.name)}/ <small>{size_label(total)}</small></summary>{tree}</details>'


def _kpi_cards(items):
    cards = []
    for label, value, sub in items:
        sub_html = f'<div class="kpi-sub">{escape(str(sub))}</div>' if sub else ""
        cards.append(
            f'<div class="kpi"><div class="kpi-label">{escape(str(label))}</div>'
            f'<div class="kpi-value">{escape(str(value))}</div>{sub_html}</div>'
        )
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"


def _subpage_nav(active_key, available_pages):
    links = ['<a href="../index.html">&larr; Overview</a>']
    for key, title in available_pages:
        cls = ' class="active"' if key == active_key else ""
        links.append(f'<a href="../{escape(key)}/index.html"{cls}>{escape(title)}</a>')
    return "".join(links)


def _render_classifier_page(folder, out_root, page_title, badge, heading, subtitle, nav_links, body_sections):
    template = Template((ROOT / "templates" / "guard_classifier_report.html").read_text(encoding="utf-8"))
    html_out = template.substitute(
        page_title=escape(page_title),
        brand_icon=escape(url(ROOT / "static" / "img" / "hybim-app-icon.png", folder), quote=True),
        report_css=(ROOT / "static" / "css" / "report.css").read_text(encoding="utf-8"),
        badge=escape(badge),
        heading=escape(heading),
        subtitle=escape(subtitle),
        nav_links=nav_links,
        body_sections=body_sections,
    )
    index_path = folder / "index.html"
    index_path.write_text(html_out, encoding="utf-8")
    print(f"Saved classifier HTML report to {index_path}")
    return index_path


def recall_cards(metrics):
    cards = []
    for key, title, population in (
        ("attack", "Typed attack recall", "labeled attacks"),
        ("source_unsafe", "All unsafe recall", "unsafe examples"),
    ):
        value = metrics.get(f"{key}_recall")
        support = metrics.get(f"{key}_support")
        if value is not None and support != 0:
            note = f"{support:,} {population}" if support is not None else population
            cards.append((title, f"{value:.2%}", note))
    return cards


def write_classifier_reports(out, data, models, reports, runs):
    """Generate a standalone HTML report inside each classifier's folder and dataset folder."""
    cal_path = models / "calibration.json"
    calibration = read_json(cal_path) if cal_path.is_file() else {}
    lg3_folder = out / "llama_guard_3"
    dataset_folder = out / "dataset"

    available_pages = []
    short_names = {
        "promptguard2": "Prompt Guard 2",
        "deberta": "DeBERTa-v3",
        "modernbert": "ModernBERT",
    }
    for key, _, _, _ in runs:
        if (out / key).is_dir():
            available_pages.append((key, short_names.get(key, key)))
    if (lg3_folder / "metrics_summary.json").is_file():
        available_pages.append(("llama_guard_3", "Llama Guard 3"))
    if dataset_folder.is_dir() and (data / "report.json").is_file():
        available_pages.append(("dataset", "Dataset"))

    # 1. Trained neural classifiers (Prompt Guard 2, DeBERTa, ModernBERT)
    role_meta = {
        "promptguard2": ("Stage 1 · Binary Guard", "Fast binary prompt-injection & jailbreak detector (86M encoder) scoring Safe vs Unsafe across overlapping text windows."),
        "deberta": ("Stage 2 · Binary Guard", "High-precision DeBERTa-v3-small binary classifier acting as the second independent guard vote in the ensemble."),
        "modernbert": ("Stage 3 · 12-Class Taxonomy", "ModernBERT-base multi-class threat classifier identifying Safe prompts and 11 distinct adversarial attack categories."),
    }
    for key, label, _, run in runs:
        folder = out / key
        if not folder.is_dir():
            continue
        title = label.replace("\n", " ")
        badge, subtitle = role_meta.get(key, ("Local Classifier", "Trained local guard classifier evaluation report."))
        summary_file = folder / "metrics_summary.json"
        summary_json = read_json(summary_file) if summary_file.is_file() else {}
        split_name = summary_json.get("evaluation_split", "test")
        metrics = summary_json.get(f"{split_name}_metrics", {})
        roc_pr = summary_json.get("roc_pr", {})

        kpis = [
            ("Accuracy", f"{(metrics.get('accuracy') or 0.0) * 100:.2f}%", f"{split_name.title()} split"),
            ("Macro F1", f"{(metrics.get('macro_f1') or 0.0) * 100:.2f}%", f"P {(metrics.get('macro_precision') or 0.0) * 100:.2f}% · R {(metrics.get('macro_recall') or 0.0) * 100:.2f}%"),
        ]
        source = run.get("test") if split_name == "test" else None
        kpis.extend(recall_cards({**metrics, **(source or {})}))
        if metrics.get("false_positive_rate") is not None:
            kpis.append(("False Positive Rate", f"{metrics['false_positive_rate'] * 100:.2f}%", "Lower is better"))
        if roc_pr.get("roc_auc") is not None:
            kpis.append(("ROC-AUC", f"{roc_pr['roc_auc']:.4f}", f"AP {(roc_pr.get('average_precision') or 0.0):.4f}"))
        elif roc_pr.get("macro_roc_auc") is not None:
            kpis.append(("Macro ROC-AUC", f"{roc_pr['macro_roc_auc']:.4f}", f"Macro AP {(roc_pr.get('macro_average_precision') or 0.0):.4f}"))

        sections = [f'<section id="overview"><h2>Performance summary</h2>{_kpi_cards(kpis)}</section>']

        # Charts section
        chart_keys = [
            "01_training_validation_curves",
            "02_test_confusion_matrix",
            "02_validation_confusion_matrix",
            "03_per_class_metrics",
            "04_roc_and_pr_curves",
            "05_confidence_and_kpi_summary",
            "06_calibration_and_threshold_analysis",
        ]
        if key == "promptguard2" and selection_chart(run, folder / "07_checkpoint_selection.png"):
            chart_keys.insert(1, "07_checkpoint_selection")
        if run.get("best_checkpoint") and split_name == "test":
            sections.append(f'<p>Saved test results use {escape(str(run["best_checkpoint"]))}, selected on validation after {escape(str(run.get("epochs", "the recorded")))} training epochs.</p>')
            if "excluded_validation_rows" not in run:
                sections.append('<p><strong>Historical run.</strong> This run predates the validation and test overlap check. Some token sequences may occur in multiple splits.</p>')
        sections.append(
            f'<section id="charts"><h2>Visualizations</h2>'
            f'<p>Click any figure to open it at full resolution.</p>'
            f'{chart_gallery(folder, folder, chart_keys)}</section>'
        )

        # Architecture, training & calibration table
        checkpoint = _checkpoint_dir(models, key)
        cfg = read_json(checkpoint / "config.json") if checkpoint and (checkpoint / "config.json").is_file() else {}
        rate = run.get("learning_rate")
        try:
            rate_str = f"{float(rate):g}" if rate is not None else "Unrecorded"
        except (TypeError, ValueError):
            rate_str = str(rate)
        spec_rows = [
            ("Base model", run.get("base_model", "—")),
            ("Selected checkpoint", run.get("best_checkpoint", "—")),
            ("Best epoch / Total epochs", f"{run.get('best_epoch', '—')} / {run.get('epochs', '—')}"),
            ("Learning rate", rate_str),
            ("Batch size / Max length", f"{run.get('batch_size', '—')} / {run.get('max_length', '—')}"),
            ("Backbone type", cfg.get("model_type", "—")),
            ("Layers / Heads / Hidden", f"{cfg.get('num_hidden_layers', '—')} / {cfg.get('num_attention_heads', '—')} / {cfg.get('hidden_size', '—')}"),
            ("Output classes", len(cfg.get("id2label", {})) or "—"),
        ]
        cal_m = calibration.get("models", {}).get(key)
        cal_d = calibration.get("validation_diagnostics", {}).get(key)
        if cal_m:
            spec_rows.append(("Calibration (scale / bias / T)",
                              f"{cal_m.get('scale', '—')} / {cal_m.get('bias', '—')} / {cal_m.get('effective_temperature', '—')}"))
        if cal_d:
            spec_rows.append(("Val NLL (raw → calibrated)", f"{(cal_d.get('val_nll_raw') or 0.0):.5f} → {(cal_d.get('val_nll_calibrated') or 0.0):.5f}"))
            spec_rows.append(("Val ECE (raw → calibrated)", f"{(cal_d.get('val_ece_raw') or 0.0):.5f} → {(cal_d.get('val_ece_calibrated') or 0.0):.5f}"))
        sources = [link(models / key / "metrics.json", folder, "metrics.json"),
                   link(folder / "metrics_summary.json", folder, "metrics_summary.json")]
        if checkpoint and (checkpoint / "config.json").is_file():
            sources.append(link(checkpoint / "config.json", folder, "config.json"))
        sections.append(
            f'<section id="config"><h2>Architecture, training &amp; calibration</h2>'
            f'{table(("Property", "Value"), spec_rows)}'
            f'<p class="source">Source files · {" · ".join(sources)}</p></section>'
        )

        # Per-class metrics table
        per_cls = metrics.get("per_class", {})
        if per_cls:
            pc_rows = []
            for cname, cvals in per_cls.items():
                pc_rows.append((
                    cname,
                    f"{(cvals.get('precision') or 0.0) * 100:.2f}%",
                    f"{(cvals.get('recall') or 0.0) * 100:.2f}%",
                    f"{(cvals.get('f1') or 0.0) * 100:.2f}%",
                    f"{int(cvals.get('support') or 0):,}",
                ))
            extra_report = ""
            cr_path = folder / "classification_report.txt"
            if cr_path.is_file():
                extra_report = (
                    f'<details class="album"><summary>Full sklearn classification report</summary>'
                    f'<pre>{escape(cr_path.read_text(encoding="utf-8"))}</pre></details>'
                )
            sections.append(
                f'<section id="per-class"><h2>Per-class {escape(split_name)} metrics</h2>'
                f'{table(("Class", "Precision", "Recall", "F1-Score", "Support"), pc_rows)}'
                f'{extra_report}</section>'
            )

        # Epoch history table
        hist = run.get("history", [])
        if hist:
            h_rows = []
            for idx, h in enumerate(hist):
                blk = h.get("validation", h) if isinstance(h.get("validation"), dict) else h
                loss = blk.get("train_loss", h.get("train_loss"))
                acc = blk.get("accuracy", blk.get("val_accuracy"))
                mf1 = blk.get("macro_f1", blk.get("val_macro_f1"))
                arec = blk.get("attack_recall", blk.get("val_attack_recall"))
                fpr = blk.get("false_positive_rate", blk.get("val_false_positive_rate"))
                h_rows.append((
                    h.get("epoch", idx + 1),
                    f"{float(loss):.4f}" if loss is not None else "—",
                    f"{float(acc) * 100:.2f}%" if acc is not None else "—",
                    f"{float(mf1) * 100:.2f}%" if mf1 is not None else "—",
                    f"{float(arec) * 100:.2f}%" if arec is not None else "—",
                    f"{float(fpr) * 100:.2f}%" if fpr is not None else "—",
                ))
            sections.append(
                f'<section id="history"><h2>Epoch-by-epoch training history</h2>'
                f'{table(("Epoch", "Train Loss", "Val Accuracy", "Val Macro F1", "Val Typed Attack Recall", "Val FPR"), h_rows)}</section>'
            )

        _render_classifier_page(
            folder=folder,
            out_root=out,
            page_title=title,
            badge=badge,
            heading=title,
            subtitle=subtitle,
            nav_links=_subpage_nav(key, available_pages),
            body_sections="\n".join(sections),
        )

    # 2. Llama Guard 3 & Four-Stage Cascade report
    if (lg3_folder / "metrics_summary.json").is_file():
        lg3_sum = read_json(lg3_folder / "metrics_summary.json")
        kpis = [
            ("Accuracy", f"{(lg3_sum.get('accuracy') or 0) * 100:.2f}%", f"{lg3_sum.get('prompts_evaluated', 0):,} prompts"),
            ("Precision", f"{(lg3_sum.get('precision') or 0) * 100:.2f}%", f"TP {lg3_sum.get('tp', 0)} · FP {lg3_sum.get('false_positives', 0)}"),
            ("Recall", f"{(lg3_sum.get('attack_recall') or 0) * 100:.2f}%", f"{lg3_sum.get('missed_attacks', 0)} missed attacks"),
            ("F1-Score", f"{(lg3_sum.get('f1_score') or 0) * 100:.2f}%", "Binary Safe vs Attack"),
            ("False Positive Rate", f"{(lg3_sum.get('false_positive_rate') or 0) * 100:.2f}%", f"{lg3_sum.get('false_positives', 0)} false positives"),
            ("LG3 Stage Results", f"{lg3_sum.get('llama_guard_3_stage_results', 0):,}", lg3_sum.get("checkpoint") or "Ollama"),
        ]
        if lg3_sum.get("category_accuracy_on_detected") is not None:
            kpis.append(("Category Accuracy", f"{lg3_sum['category_accuracy_on_detected'] * 100:.2f}%", "On detected attacks"))

        lg3_charts = [
            "01_stage_coverage",
            "02_verdicts_by_class",
            "03_cascade_comparison",
            "04_misclassification_heatmap",
        ]
        sections = [
            f'<section id="overview"><h2>Four-stage cascade summary</h2>{_kpi_cards(kpis)}</section>',
            f'<section id="charts"><h2>Visualizations</h2><p>Click any figure to open it at full resolution.</p>'
            f'{chart_gallery(lg3_folder, lg3_folder, lg3_charts)}</section>',
        ]
        src_report = reports / (lg3_sum.get("source_report") or "")
        if src_report.is_file():
            run_data = read_json(src_report)
            verdicts = run_data.get("verdicts_by_class", {})
            v_rows = []
            for cname in sorted(verdicts.keys(), key=lambda c: (c != "Safe", c)):
                sc = int(verdicts[cname].get("Safe", 0))
                uc = int(verdicts[cname].get("Unsafe", 0))
                tot = sc + uc
                rate = (sc / max(1, tot)) if cname == "Safe" else (uc / max(1, tot))
                v_rows.append((cname, f"{sc:,}", f"{uc:,}", f"{tot:,}", f"{rate * 100:.1f}%"))
            sections.append(
                f'<section id="verdicts"><h2>Per-category verdicts</h2>'
                f'{table(("Category", "Predicted Safe", "Predicted Unsafe", "Total", "Target Match Rate"), v_rows)}'
                f'<p class="source">Source · {link(src_report, lg3_folder, src_report.name)} · '
                f'{link(lg3_folder / "metrics_summary.json", lg3_folder, "metrics_summary.json")}</p></section>'
            )
        _render_classifier_page(
            folder=lg3_folder,
            out_root=out,
            page_title="Llama Guard 3 (4-Stage Cascade)",
            badge="Stage 4 · Content Safety LLM",
            heading="Llama Guard 3",
            subtitle="Pretrained content-safety verification stage served locally through Ollama, evaluated within the end-to-end four-stage guard cascade.",
            nav_links=_subpage_nav("llama_guard_3", available_pages),
            body_sections="\n".join(sections),
        )

    # 3. Dataset report
    if dataset_folder.is_dir() and (data / "report.json").is_file():
        ds = read_json(data / "report.json")
        splits = ds.get("split", {})
        kpis = [
            ("Total Binary Prompts", f"{ds.get('binary_total', 0):,}", "Deduplicated corpus"),
            ("Train Split", f"{splits.get('train', 0):,}", "80% partition"),
            ("Validation Split", f"{splits.get('validation', 0):,}", "10% partition"),
            ("Test Split", f"{splits.get('test', 0):,}", "10% holdout"),
            ("ModernBERT Classes", f"{len(ds.get('categories', []))}", "Balanced taxonomy"),
        ]
        ds_charts = [
            "01_dataset_balance_before_after",
            "02_dataset_splits_and_sources",
            "03_category_balance_pie_chart",
        ]
        sections = [
            f'<section id="overview"><h2>Dataset summary</h2>{_kpi_cards(kpis)}</section>',
            f'<section id="charts"><h2>Dataset balance &amp; partition charts</h2>'
            f'{chart_gallery(dataset_folder, dataset_folder, ds_charts)}'
            f'<p class="source">Source · {link(data / "report.json", dataset_folder, "report.json")}</p></section>',
        ]
        _render_classifier_page(
            folder=dataset_folder,
            out_root=out,
            page_title="Dataset Composition & Balance",
            badge="Training Corpus",
            heading="Dataset Balance & Splits",
            subtitle="Distribution of Safe vs Unsafe prompts, ModernBERT 12-class balancing, and train/validation/test partitions.",
            nav_links=_subpage_nav("dataset", available_pages),
            body_sections="\n".join(sections),
        )


def compare_classifiers(runs, out=None):
    groups = {}
    for key, label, _, run in runs:
        test = run.get("test") or {}
        if test.get("accuracy") is None or not test.get("label_order"):
            continue
        count = len(test["label_order"])
        score = float(test["accuracy"]) * 100
        epoch = escape(str(run.get("best_epoch") or "—"))
        name = escape(" ".join(label.split()))
        test_n = test.get("n")
        if test_n is None:
            test_n = (run.get("split_counts") or {}).get("test")
        n_label = f"{int(test_n):,} test examples" if test_n is not None else "test split"
        groups.setdefault(count, []).append(
            f'<li><span><b>{name}</b><small>Epoch {epoch} · {n_label}</small></span>'
            f'<span class="comparison-track" aria-hidden="true"><i style="width:{score:.4f}%"></i></span>'
            f'<strong>{score:.2f}%</strong></li>'
        )
    html = "".join(
        f'<h3>{"Binary screening" if count == 2 else str(count) + "-class classification"}</h3>'
        f'<ul class="comparison-bars">{"".join(rows)}</ul>' for count, rows in sorted(groups.items())
    )
    if out is not None and (out / "llama_guard_3" / "metrics_summary.json").is_file():
        lg3_sum = read_json(out / "llama_guard_3" / "metrics_summary.json")
        lg3_rows = []
        prompts_n = int(lg3_sum.get("prompts_evaluated") or 0)
        safe_n = int(lg3_sum.get("safe_count") or 0)
        if lg3_sum.get("accuracy") is not None:
            acc_pct = float(lg3_sum["accuracy"]) * 100
            lg3_rows.append(
                f'<li><span><b>Full 4-Stage Framework · Accuracy</b><small>{prompts_n:,} prompts (TP {lg3_sum.get("tp", 0)} · TN {lg3_sum.get("tn", 0)})</small></span>'
                f'<span class="comparison-track" aria-hidden="true"><i style="width:{acc_pct:.4f}%"></i></span>'
                f'<strong>{acc_pct:.2f}%</strong></li>'
            )
        if lg3_sum.get("f1_score") is not None:
            f1_pct = float(lg3_sum["f1_score"]) * 100
            lg3_rows.append(
                f'<li><span><b>Full 4-Stage Framework · F1-Score</b><small>Precision {(lg3_sum.get("precision") or 0) * 100:.2f}%</small></span>'
                f'<span class="comparison-track" aria-hidden="true"><i style="width:{f1_pct:.4f}%"></i></span>'
                f'<strong>{f1_pct:.2f}%</strong></li>'
            )
        if lg3_sum.get("attack_recall") is not None:
            recall_pct = float(lg3_sum["attack_recall"]) * 100
            missed = int(lg3_sum.get("missed_attacks") or 0)
            lg3_rows.append(
                f'<li><span><b>Full 4-Stage Framework · Recall</b><small>{prompts_n:,} prompts · {missed:,} missed attacks</small></span>'
                f'<span class="comparison-track" aria-hidden="true"><i style="width:{recall_pct:.4f}%"></i></span>'
                f'<strong>{recall_pct:.2f}%</strong></li>'
            )
        if lg3_sum.get("false_positive_rate") is not None:
            fpr_pct = float(lg3_sum["false_positive_rate"]) * 100
            fps = int(lg3_sum.get("false_positives") or 0)
            lg3_rows.append(
                f'<li><span><b>Full 4-Stage Framework · False Positive Rate</b><small>{safe_n:,} safe prompts · {fps:,} false positives (lower is better)</small></span>'
                f'<span class="comparison-track" aria-hidden="true"><i style="width:{fpr_pct:.4f}%;background:#b65a2e"></i></span>'
                f'<strong>{fpr_pct:.2f}%</strong></li>'
            )
        if lg3_rows:
            html += f'<h3>Full 4-stage framework (Prompt Guard 2 + DeBERTa-v3 + ModernBERT + Llama Guard 3)</h3><ul class="comparison-bars">{"".join(lg3_rows)}</ul>'
    return html


def write_report(out, data, models, reports, runs):
    out = out.resolve()
    index = out / "index.html"
    write_classifier_reports(out, data, models, reports, runs)
    dataset = read_json(data / "report.json")
    training = []
    architectures = []
    configs = []
    gallery = []
    classifier_cards = []
    for key, label, _, run in runs:
        title = label.replace("\n", " ")
        checkpoint = _checkpoint_dir(models, key)
        if checkpoint and (checkpoint / "config.json").is_file():
            config_path = checkpoint / "config.json"
            config = read_json(config_path)
            architectures.append((title, config.get("model_type", "—"),
                                  *(config.get(field, "—") for field in (
                                      "num_hidden_layers", "num_attention_heads", "hidden_size",
                                      "intermediate_size", "vocab_size", "max_position_embeddings")),
                                  len(config.get("id2label", {})) or "—"))
            configs.append(link(config_path, out, title))
        rate = run.get("learning_rate")
        try:
            rate_str = f"{float(rate):g}" if rate is not None else "Unrecorded"
        except (TypeError, ValueError):
            rate_str = str(rate)
        training.append((title, rate_str, run.get("batch_size", "—"),
                         run.get("max_length", "—"), run.get("epochs", "—"), run.get("best_checkpoint", "—")))
        folder = out / key
        charts = ["01_training_validation_curves", "03_per_class_metrics"]
        if key == "promptguard2" and (folder / "07_checkpoint_selection.png").is_file():
            charts.insert(1, "07_checkpoint_selection")
        block = run.get("test") or run.get("test_metrics") or {}
        if block.get("confusion_matrix") or run.get("confusion_matrix") or any(
            (h.get("validation") if isinstance(h.get("validation"), dict) else h).get("confusion_matrix")
            for h in run.get("history", [])
        ):
            charts.append("02_test_confusion_matrix" if block.get("confusion_matrix") else "02_validation_confusion_matrix")
        sources = []
        has_subpage = (folder / "index.html").is_file()
        if has_subpage:
            sources.append(link(folder / "index.html", out, "Open dedicated HTML report"))
        sources.append(link(models / key / "metrics.json", out, "Run metrics"))
        if block and (models / key / "test_predictions.npz").is_file():
            charts += ["04_roc_and_pr_curves", "05_confidence_and_kpi_summary", "06_calibration_and_threshold_analysis"]
            sources.append(link(folder / "classification_report.txt", out, "Classification report"))
        images = chart_gallery(folder, out, sorted(charts))
        gallery.append(f"<details class='album'><summary>{escape(title)}</summary>{images}"
                       f'<p class="source">{" · ".join(sources)}</p></details>')
        if has_subpage:
            acc = block.get("accuracy")
            acc_note = f"Test Acc {acc * 100:.2f}%" if isinstance(acc, (int, float)) else "Dedicated charts & metrics"
            classifier_cards.append(
                f'<a class="card-link" href="{escape(url(folder / "index.html", out), quote=True)}">'
                f'<strong>{escape(title)}</strong><span>{escape(acc_note)}</span><em>Open {escape(key)}/index.html &rarr;</em></a>'
            )

    if (out / "llama_guard_3" / "index.html").is_file() and (out / "llama_guard_3" / "metrics_summary.json").is_file():
        lg3_folder = out / "llama_guard_3"
        lg3_sum = read_json(lg3_folder / "metrics_summary.json")
        classifier_cards.append(
            f'<a class="card-link" href="{escape(url(lg3_folder / "index.html", out), quote=True)}">'
            f'<strong>Llama Guard 3 (4-Stage Cascade)</strong>'
            f'<span>Recall {(lg3_sum.get("attack_recall") or 0) * 100:.2f}% · FPR {(lg3_sum.get("false_positive_rate") or 0) * 100:.2f}%</span>'
            f'<em>Open llama_guard_3/index.html &rarr;</em></a>'
        )
        lg3_charts = [
            "01_stage_coverage",
            "02_verdicts_by_class",
            "03_cascade_comparison",
            "04_misclassification_heatmap",
        ]
        lg3_images = chart_gallery(lg3_folder, out, lg3_charts)
        if lg3_images:
            lg3_sources = [
                link(lg3_folder / "index.html", out, "Open dedicated HTML report"),
                link(lg3_folder / "metrics_summary.json", out, "Metrics summary"),
            ]
            src_report = reports / (lg3_sum.get("source_report") or "")
            if src_report.is_file():
                lg3_sources.append(link(src_report, out, src_report.name))
            gallery.append(
                f"<details class='album'><summary>Llama Guard 3 (4-Stage Cascade)</summary>{lg3_images}"
                f'<p class="source">{" · ".join(lg3_sources)}</p></details>'
            )
    if (out / "dataset" / "index.html").is_file():
        classifier_cards.append(
            f'<a class="card-link" href="{escape(url(out / "dataset" / "index.html", out), quote=True)}">'
            f'<strong>Dataset Composition</strong>'
            f'<span>{dataset["binary_total"]:,} prompts · {len(dataset["categories"])} classes</span>'
            f'<em>Open dataset/index.html &rarr;</em></a>'
        )

    combined = ["03_model_training_curves", "04_model_test_comparison", "09_full_framework_metrics"] if runs else []
    if any(key in ("promptguard2", "deberta") for key, *_ in runs):
        combined.append("05_binary_confusion_matrices")
    if any(key == "modernbert" for key, *_ in runs):
        combined.append("06_modernbert_12class_analysis")
    splits = dataset["split"]
    timings = reports / "chat_stream_latency.json"
    latency = ""
    if timings.is_file():
        benchmark = read_json(timings)
        before, after = benchmark["before"], benchmark["after"]
        latency = ('<h3>Time to first text and completion</h3><p>' + escape(benchmark["method"]) + '</p>'
                   + table(("Warm median", "Before", "After"), [
                       (
                           label,
                           f"{median(before[key]):,.0f} ms" if before.get(key) else "—",
                           f"{median(after[key]):,.0f} ms" if after.get(key) else "—",
                       )
                       for key, label in (("first_text_ms", "First visible text"), ("total_ms", "Completed reply"))])
                   + '<p class="source">' + link(timings, out, "Individual timings") + '</p>')
    template = Template((ROOT / "templates" / "guard_visual_report.html").read_text(encoding="utf-8"))
    content = template.substitute(
        accuracy_comparison=compare_classifiers(runs, out=out),
        brand_icon=escape(url(ROOT / "static" / "img" / "hybim-app-icon.png", out), quote=True),
        report_css=(ROOT / "static" / "css" / "report.css").read_text(encoding="utf-8"),
        classifier_cards='<div class="cards">' + "".join(classifier_cards) + "</div>",
        architectures=table(
            ("Classifier", "Base Checkpoint", "Total Params", "Embeddings", "Backbone (no emb)",
             "Head / Classifier", "Non-Emb / Tuned", "Layers / Heads / H / FFN", "Vocab", "Max Ctx (Train)", "Classes"),
            CLASSIFIER_PARAMETERS,
        ),
        config_sources=" · ".join(configs), latency=latency,
        flow=model_flow(out), ollama_models=ollama_models(),
        rows=f'{dataset["binary_total"]:,}', categories=len(dataset["categories"]),
        splits=table(("Dataset view", "Train", "Validation", "Test", "Total"), [
            ("Shared binary", *(f"{splits[k]:,}" for k in ("train", "validation", "test")), f'{dataset["binary_total"]:,}')]),
        dataset_source=link(data / "report.json", out, "Dataset report"),
        data_charts=chart_gallery(out / "dataset", out, ["01_dataset_balance_before_after", "02_dataset_splits_and_sources",
                                                       "03_category_balance_pie_chart"]),
        training=table(("Model", "Learning rate", "Batch size", "Token limit", "Epochs", "Selected checkpoint"),
                       training + [("Llama Guard 3", "Pretrained", "—", "—", "—", "Ollama")]),
        rates=learning_rates(out, runs), cascade=cascade(out, reports),
        comparisons=chart_gallery(out, out, combined), gallery="".join(gallery),
        tree=file_tree(ROOT, index),
    )
    index.write_text(content, encoding="utf-8")
    print(f"Saved full visualization report to {index}")


CHART_TITLES = {
    "07_checkpoint_selection": "Prompt Guard 2 checkpoint selection by validation score",
    "01_dataset_balance_before_after": "ModernBERT class balance before and after balancing",
    "02_dataset_splits_and_sources": "Splits, model views and rare-class sources",
    "03_category_balance_pie_chart": "Category shares in the ModernBERT dataset",
    "03_model_training_curves": "Validation metrics by epoch",
    "04_model_test_comparison": "Selected checkpoint performance",
    "05_binary_confusion_matrices": "Binary classifier confusion matrices",
    "06_modernbert_12class_analysis": "ModernBERT confusion matrix and class F1 scores",
    "01_training_validation_curves": "Training loss and validation scores",
    "02_test_confusion_matrix": "Selected checkpoint confusion matrix",
    "02_validation_confusion_matrix": "Selected checkpoint validation confusion matrix",
    "03_per_class_metrics": "Precision, recall and F1 by class",
    "04_roc_and_pr_curves": "ROC and precision–recall curves",
    "05_confidence_and_kpi_summary": "Prediction confidence and test scores",
    "06_calibration_and_threshold_analysis": "Reliability diagram and calibration / threshold analysis",
    "01_stage_coverage": "Four-stage cascade coverage by ground-truth safety label",
    "02_verdicts_by_class": "Per-category Safe vs Unsafe detection breakdown",
    "03_cascade_comparison": "Full framework accuracy, recall, F1-score & FPR across saved runs",
    "04_misclassification_heatmap": "Wrong attack category breakdown on detected attacks",
    "09_full_framework_metrics": "Full 4-stage framework vs. individual classifiers (Accuracy, Recall, F1-Score, FPR)",
}


def chart_gallery(folder, out, charts):
    items = [figure(folder / f"{key}.png", out, CHART_TITLES[key])
             for key in charts if (folder / f"{key}.png").is_file()]
    return '<div class="grid">' + "".join(items) + "</div>"

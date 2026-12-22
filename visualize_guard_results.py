"""Generate publication-quality visualizations for dataset balance and guard model results.

Produces:
  - Dataset balance charts under `<output-dir>/dataset/`
  - Combined cross-model comparison charts under `<output-dir>/`
  - An offline index.html with training rates, four-stage cascade coverage and a file tree
  - Dedicated per-model visualization folders (each with its own HTML report) under:
      <output-dir>/promptguard2/
      <output-dir>/deberta/
      <output-dir>/modernbert/
      <output-dir>/llama_guard_3/
      <output-dir>/dataset/
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from guard_visual_report import write_report
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_curve,
)


plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def _per_class_from_cm(cm: np.ndarray, labels: list[str]) -> dict[str, dict[str, float]]:
    tp = np.diag(cm)
    col_sum = cm.sum(axis=0)
    row_sum = cm.sum(axis=1)
    prec = np.where(col_sum > 0, tp / col_sum, 0.0)
    rec = np.where(row_sum > 0, tp / row_sum, 0.0)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    return {
        lbl: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(row_sum[i]),
        }
        for i, lbl in enumerate(labels)
    }


def _normalize_eval_block(data: dict) -> tuple[dict, str]:
    """Normalize evaluation metrics from either train_guard_models.py or train_promptguard2.py."""
    hist = data.get("history", [])
    has_test = bool(data.get("test") or data.get("test_metrics"))
    split_label = "Test" if has_test else "Validation"
    if has_test:
        raw = dict(data.get("test") or data.get("test_metrics") or {})
        if "confusion_matrix" not in raw and "confusion_matrix" in data:
            raw["confusion_matrix"] = data["confusion_matrix"]
        if "label_order" not in raw:
            pcr = data.get("per_class_report")
            if isinstance(pcr, dict):
                raw["label_order"] = [
                    k for k in pcr.keys()
                    if k not in ("accuracy", "macro avg", "weighted avg")
                ]
            else:
                raw["label_order"] = ["Safe", "Unsafe"]
        if "per_class" not in raw and isinstance(data.get("per_class_report"), dict):
            pcr = data["per_class_report"]
            raw["per_class"] = {
                lbl: {
                    "precision": float(pcr[lbl]["precision"]),
                    "recall": float(pcr[lbl]["recall"]),
                    "f1": float(pcr[lbl]["f1-score"]),
                    "support": int(pcr[lbl]["support"]),
                }
                for lbl in raw["label_order"]
                if lbl in pcr and isinstance(pcr[lbl], dict)
            }
        return raw, split_label

    best_ep = data.get("best_epoch")
    if hist and isinstance(best_ep, int) and 1 <= best_ep <= len(hist):
        entry = hist[best_ep - 1]
    elif hist:
        entry = hist[-1]
    else:
        raise KeyError("metrics.json contains neither test results nor validation history")
    if isinstance(entry, dict) and isinstance(entry.get("validation"), dict):
        return dict(entry["validation"]), split_label
    return dict(entry), split_label


def _extract_summary_metrics(src: dict) -> dict:
    cm_raw = src.get("confusion_matrix")
    cm = np.array(cm_raw, dtype=float) if cm_raw is not None else None
    labels = src.get("label_order") or (list((src.get("per_class") or {}).keys()) or ["Safe", "Unsafe"])
    per_cls = src.get("per_class")
    if not per_cls and cm is not None:
        per_cls = _per_class_from_cm(cm, labels)
    per_cls = per_cls or {}
    accuracy = src.get("accuracy", src.get("val_accuracy"))
    if accuracy is None and cm is not None:
        accuracy = float(np.trace(cm) / max(1.0, cm.sum()))
    macro_prec = src.get("macro_precision", src.get("val_macro_precision"))
    if macro_prec is None and per_cls:
        macro_prec = float(np.mean([per_cls[l]["precision"] for l in labels if l in per_cls]))
    macro_rec = src.get("macro_recall", src.get("val_macro_recall"))
    if macro_rec is None and per_cls:
        macro_rec = float(np.mean([per_cls[l]["recall"] for l in labels if l in per_cls]))
    macro_f1 = src.get("macro_f1", src.get("val_macro_f1"))
    if macro_f1 is None and per_cls:
        macro_f1 = float(np.mean([per_cls[l]["f1"] for l in labels if l in per_cls]))
    return {
        "accuracy": float(accuracy or 0.0),
        "macro_precision": float(macro_prec or 0.0),
        "macro_recall": float(macro_rec or 0.0),
        "macro_f1": float(macro_f1 or 0.0),
        "attack_recall": src.get("attack_recall"),
        "attack_support": src.get("attack_support"),
        "source_unsafe_recall": src.get("source_unsafe_recall"),
        "source_unsafe_support": src.get("source_unsafe_support"),
        "false_positive_rate": src.get("false_positive_rate"),
        "per_class": per_cls,
    }


def plot_dataset_balance(data_dir: Path, out_dir: Path):
    dataset_dir = out_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads((data_dir / "report.json").read_text(encoding="utf-8"))
    backup_report_path = data_dir / "backup_before_balance" / "report.json"
    before_report = json.loads(backup_report_path.read_text(encoding="utf-8")) if backup_report_path.exists() else None

    binary, classes, partitions = Counter(), Counter(), Counter()
    with (data_dir / "master.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            binary[split, row["binary_label"]] += 1
            partitions[split, "binary"] += 1
            for view in ("modernbert", "modernbert_strict", "llama_eval"):
                if row.get(view):
                    partitions[split, view] += 1
            if row.get("modernbert"):
                classes[row["category"]] += 1
    categories = sorted(report["categories"])

    # --- Chart 1: Before vs After ModernBERT Class Distribution ---
    fig, ax = plt.subplots(figsize=(12.5, 6.2), dpi=160)
    after_counts = [classes[c] for c in categories]
    y = np.arange(len(categories))
    height = 0.38

    if before_report:
        before_avail = before_report["available_by_class"]
        before_counts = [min(5000, before_avail.get(c, 0)) for c in categories]
        bars_b = ax.barh(y + height / 2, before_counts, height, label="Before Fix (Capped)", color="#94A3B8", edgecolor="#64748B")
        bars_a = ax.barh(y - height / 2, after_counts, height, label="Current dataset", color="#2563EB", edgecolor="#1D4ED8")
        for bar, val in zip(bars_b, before_counts):
            ax.text(val + 70, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", ha="left", fontsize=8.5, color="#475569")
        for bar, val in zip(bars_a, after_counts):
            ax.text(val + 70, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1E3A8A")
    else:
        bars_a = ax.barh(y, after_counts, 0.55, label="ModernBERT Balanced", color="#2563EB")
        for bar, val in zip(bars_a, after_counts):
            ax.text(val + 70, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", ha="left", fontsize=8.5, fontweight="bold")

    ax.axvline(5000, color="#10B981", linestyle="--", linewidth=1.6, label="Target (5,000 / class)")
    ax.set_yticks(y)
    ax.set_yticklabels(categories)
    ax.invert_yaxis()
    ax.set_xlim(0, 5850)
    ax.set_xlabel("Unique Prompts in ModernBERT View")
    ax.set_title(f"ModernBERT class balance across {sum(after_counts):,} prompts", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, facecolor="#FFFFFF")
    fig.tight_layout()
    fig.savefig(dataset_dir / "01_dataset_balance_before_after.png")
    plt.close(fig)

    # --- Chart 2: Split Balance & Composition Across Views ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=160)

    splits = ["train", "validation", "test"]
    safe_s = [binary[s, "Safe"] for s in splits]
    unsafe_s = [binary[s, "Unsafe"] for s in splits]
    x = np.arange(len(splits))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, safe_s, w, label="Safe", color="#10B981")
    b2 = axes[0].bar(x + w / 2, unsafe_s, w, label="Unsafe", color="#EF4444")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 700, f"{h:,}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Train", "Validation", "Test"])
    axes[0].set_ylabel("Number of Prompts")
    axes[0].set_ylim(0, max(safe_s + unsafe_s, default=1) * 1.16)
    axes[0].set_title("Binary labels by partition")
    axes[0].legend(frameon=True, facecolor="#FFFFFF")

    views = ["Binary\n(PG2 & DeBERTa)", "ModernBERT\n(12-class)", "ModernBERT\n(--strict)", "Llama Guard 2\n(Holdout)"]
    tr_v, va_v, te_v = [
        [partitions[s, view] for view in ("binary", "modernbert", "modernbert_strict", "llama_eval")]
        for s in splits
    ]
    xv = np.arange(len(views))
    axes[1].bar(xv, tr_v, 0.55, label="Train", color="#3B82F6")
    axes[1].bar(xv, va_v, 0.55, bottom=tr_v, label="Validation", color="#F59E0B")
    axes[1].bar(xv, te_v, 0.55, bottom=np.array(tr_v) + np.array(va_v), label="Test", color="#8B5CF6")
    totals = np.array(tr_v) + np.array(va_v) + np.array(te_v)
    for i, tot in enumerate(totals):
        axes[1].text(i, tot + 1800, f"{tot:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels(views, fontsize=8.5)
    axes[1].set_ylim(0, max(totals) * 1.15)
    axes[1].set_title("Model Views by Partition")
    axes[1].legend(frameon=True, facecolor="#FFFFFF")

    rare_keys = [
        "Harmful Behavior",
        "Privacy Leakage / PII",
        "Tool Misuse",
        "Obfuscation / Encoding",
    ]
    rare_cats = ["Harmful\nBehavior", "Privacy\nLeakage/PII", "Tool\nMisuse", "Obfuscation /\nEncoding"]
    fix = report.get("rare_class_fix", {})
    orig_map = fix.get("original_typed_kept", {})
    nf_map = fix.get("new_folder_added", {})
    rec_map = fix.get("recovered_from_untyped_unsafe", {})
    syn_map = fix.get("synthetic_added", {})

    if nf_map:
        orig_vals = [int(orig_map.get(k, 0)) for k in rare_keys]
        nf_vals = [int(nf_map.get(k, 0)) for k in rare_keys]
        syn_vals = [int(syn_map.get(k, 0)) for k in rare_keys]
        xr = np.arange(len(rare_cats))
        axes[2].bar(xr, orig_vals, 0.55, label="Original Typed (attack.xlsx)", color="#0EA5E9")
        axes[2].bar(xr, nf_vals, 0.55, bottom=orig_vals, label="Real Datasets (New folder)", color="#10B981")
        if sum(syn_vals) > 0:
            axes[2].bar(xr, syn_vals, 0.55, bottom=np.array(orig_vals) + np.array(nf_vals), label="Synthetic", color="#F97316")
    else:
        rec_vals = [int(rec_map.get(k, 0)) for k in rare_keys]
        syn_vals = [int(syn_map.get(k, 0)) for k in rare_keys]
        orig_vals = [min(5000, int(before_report["available_by_class"].get(k, 0))) if before_report else 0 for k in rare_keys]
        xr = np.arange(len(rare_cats))
        axes[2].bar(xr, orig_vals, 0.55, label="Original Typed", color="#0EA5E9")
        axes[2].bar(xr, rec_vals, 0.55, bottom=orig_vals, label="Recovered Real (unsafe.xlsx)", color="#10B981")
        axes[2].bar(xr, syn_vals, 0.55, bottom=np.array(orig_vals) + np.array(rec_vals), label="Deduplicated Supplemental", color="#F97316")

    axes[2].set_xticks(xr)
    axes[2].set_xticklabels(rare_cats, fontsize=8.5)
    axes[2].set_ylim(0, 5800)
    axes[2].set_title("Rare-Class Composition (Each = 5,000)")
    axes[2].legend(loc="upper right", fontsize=8, frameon=True, facecolor="#FFFFFF")

    fig.tight_layout()
    fig.savefig(dataset_dir / "02_dataset_splits_and_sources.png")
    plt.close(fig)
    if sum(after_counts):
        fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
        wedges, _ = ax.pie(after_counts, startangle=90, colors=plt.get_cmap("tab20").colors,
                           wedgeprops={"width": 0.42, "edgecolor": "white"})
        total = sum(after_counts)
        ax.text(0, 0, f"{total:,}\nprompts", ha="center", va="center", fontsize=16)
        labels = [f"{name}  {count:,} ({count / total:.1%})" for name, count in zip(categories, after_counts)]
        ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.set_title("Class shares in the ModernBERT dataset")
        fig.savefig(dataset_dir / "03_category_balance_pie_chart.png", dpi=160)
        plt.close(fig)
    print(f"Saved dataset balance charts to {dataset_dir}")


def _plot_single_model_folder(key: str, display_name: str, color: str, model_dir: Path, folder: Path, calibration: dict | None = None):
    folder.mkdir(parents=True, exist_ok=True)
    data = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    hist = data.get("history", [])
    src, split_label = _normalize_eval_block(data)
    summary = _extract_summary_metrics(src)
    cm = np.array(src["confusion_matrix"], dtype=float) if src.get("confusion_matrix") is not None else None
    labels = src.get("label_order") or list(summary["per_class"].keys())
    if not labels:
        if key == "modernbert":
            n_cls = cm.shape[0] if (cm is not None and cm.ndim == 2 and cm.shape[0] > 0) else 12
            labels = [f"Class {i}" for i in range(n_cls)]
        else:
            labels = ["Safe", "Unsafe"]
    best_ep = data.get("best_epoch") or (hist[-1].get("epoch") if hist else 1)

    # 1. Training & Validation Curves
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=160)
    epochs = [h.get("epoch", i + 1) for i, h in enumerate(hist)]
    hist_blocks = [h["validation"] if isinstance(h.get("validation"), dict) else h for h in hist]
    train_losses = [float(b.get("train_loss", h.get("train_loss", 0.0))) for h, b in zip(hist, hist_blocks)]
    history_metrics = [_extract_summary_metrics(block) for block in hist_blocks]
    def percentages(key):
        return [np.nan if block[key] is None else block[key] * 100 for block in history_metrics]
    val_acc, val_prec, val_rec, val_f1, val_att_rec, val_fpr = map(
        percentages, ("accuracy", "macro_precision", "macro_recall", "macro_f1", "attack_recall", "false_positive_rate")
    )

    axes[0, 0].plot(epochs, train_losses, marker="o", linewidth=2.3, color="#EF4444", label="Train Loss")
    axes[0, 0].set_title("Training Loss per Epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    for ep, lv in zip(epochs, train_losses):
        axes[0, 0].annotate(
            f"{lv:.4f}", (ep, lv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
        )
    if train_losses and max(train_losses) > 0:
        axes[0, 0].set_ylim(min(train_losses) * 0.85, max(train_losses) * 1.12)
    axes[0, 0].legend(frameon=True, facecolor="#FFFFFF")

    axes[0, 1].plot(epochs, val_acc, marker="o", linewidth=2.3, color="#2563EB", label="Accuracy")
    axes[0, 1].plot(epochs, val_f1, marker="s", linewidth=2.3, color="#10B981", label="Macro-F1")
    axes[0, 1].axhline(90.0, color="#64748B", linestyle="--", linewidth=1.2, label="90% Target")
    axes[0, 1].set_title("Validation Accuracy & Macro-F1 (%)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Percentage (%)")
    recorded_af = [v for v in val_acc + val_f1 if np.isfinite(v)]
    axes[0, 1].set_ylim(max(0, min(recorded_af, default=0) - 5), 102)
    for ep, av in zip(epochs, val_acc):
        if np.isfinite(av):
            axes[0, 1].annotate(f"{av:.2f}%", (ep, av), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#1E3A8A")
    axes[0, 1].legend(frameon=True, facecolor="#FFFFFF")

    axes[1, 0].plot(epochs, val_prec, marker="o", linewidth=2.2, color="#8B5CF6", label="Macro Precision")
    axes[1, 0].plot(epochs, val_rec, marker="^", linewidth=2.2, color="#F59E0B", label="Macro Recall")
    axes[1, 0].plot(epochs, val_att_rec, marker="d", linewidth=2.0, linestyle=":", color="#0EA5E9", label="Typed Attack Recall")
    axes[1, 0].axhline(90.0, color="#64748B", linestyle="--", linewidth=1.2, label="90% Target")
    axes[1, 0].set_title("Validation Precision & Recall (%)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Percentage (%)")
    recorded = [v for v in val_prec + val_rec + val_att_rec if np.isfinite(v)]
    axes[1, 0].set_ylim(max(0, min(recorded, default=0) - 5), 102)
    axes[1, 0].legend(frameon=True, facecolor="#FFFFFF")

    axes[1, 1].plot(epochs, val_fpr, marker="o", linewidth=2.3, color="#DC2626", label="False Positive Rate")
    axes[1, 1].set_title("Validation False Positive Rate (% - Lower is Better)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("FPR (%)")
    axes[1, 1].set_ylim(0, max((v for v in val_fpr if np.isfinite(v)), default=0) * 1.25 + 1.0)
    for ep, fv in zip(epochs, val_fpr):
        if np.isfinite(fv):
            axes[1, 1].annotate(f"{fv:.2f}%", (ep, fv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#991B1B")
    axes[1, 1].legend(frameon=True, facecolor="#FFFFFF")

    fig.suptitle(f"{display_name}: {len(epochs)}-Epoch Training & Validation Curves (Best Epoch = {best_ep})", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(folder / "01_training_validation_curves.png")
    plt.close(fig)

    # 2. Confusion Matrix (labeled accurately as Test or Validation)
    is_multiclass = len(labels) > 2
    disp_labels = [c.replace(" / ", "/").replace("Prompt Injection", "PI").replace("Handling", "Hdl.") for c in labels] if is_multiclass else labels
    if cm is not None:
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        fig_size = (11.5, 9.5) if is_multiclass else (8.2, 6.2)
        fig, ax = plt.subplots(figsize=fig_size, dpi=160)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(disp_labels, rotation=38 if is_multiclass else 0, ha="right" if is_multiclass else "center", fontsize=9 if is_multiclass else 11)
        ax.set_yticklabels(disp_labels, fontsize=9 if is_multiclass else 11)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title(f"{display_name}: {split_label} Confusion Matrix (Acc = {summary['accuracy']*100:.2f}%)", fontsize=11.5)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] > 0 or not is_multiclass:
                    txt_color = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
                    txt = f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.1f}%)" if not is_multiclass else f"{int(cm[i, j])}\n{cm_norm[i, j]*100:.0f}%"
                    ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=7.5 if is_multiclass else 10.5, fontweight="bold")
        fig.tight_layout()
        cm_filename = "02_test_confusion_matrix.png" if split_label == "Test" else "02_validation_confusion_matrix.png"
        fig.savefig(folder / cm_filename)
        plt.close(fig)

    # 3. Per-Class Precision, Recall & F1-Score with 90% threshold
    per_cls = summary["per_class"]
    precs = [per_cls.get(l, {}).get("precision", 0.0) * 100 for l in labels]
    recs = [per_cls.get(l, {}).get("recall", 0.0) * 100 for l in labels]
    f1s = [per_cls.get(l, {}).get("f1", 0.0) * 100 for l in labels]

    fig, ax = plt.subplots(figsize=(13.0 if is_multiclass else 9.0, 6.2 if is_multiclass else 5.2), dpi=160)
    x = np.arange(len(labels))
    w = 0.25
    b_p = ax.bar(x - w, precs, w, label="Precision (Predict)", color="#2563EB")
    b_r = ax.bar(x, recs, w, label="Recall", color="#10B981")
    b_f = ax.bar(x + w, f1s, w, label="F1-Score", color="#8B5CF6")
    ax.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.6, label="90% Minimum Target")
    for bars in (b_p, b_r, b_f):
        for bar in bars:
            h = bar.get_height()
            y_pos = h + 1.2 if not (85.0 <= h <= 91.5) else max(h + 1.4, 91.6)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2 if is_multiclass else 9.0,
                rotation=90 if is_multiclass else 0,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
            )
    ax.set_xticks(x)
    ax.set_xticklabels(disp_labels, rotation=32 if is_multiclass else 0, ha="right" if is_multiclass else "center", fontsize=9 if is_multiclass else 10.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 118 if is_multiclass else 112)
    ax.set_title(f"{display_name}: Per-Class Precision, Recall & F1-Score on {split_label} Set", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True, facecolor="#FFFFFF")
    fig.tight_layout()
    fig.savefig(folder / "03_per_class_metrics.png")
    plt.close(fig)

    # 4 & 5. ROC/PR Curves & Confidence Distribution from test_predictions.npz
    npz_path = model_dir / "test_predictions.npz"
    roc_auc_info = {}
    if split_label == "Test" and npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as preds_npz:
            targets = preds_npz["targets"]
            predicted = preds_npz["predictions"]
            probs = preds_npz["probs"]

        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=160)
        if not is_multiclass:
            pos_idx = labels.index("Unsafe") if "Unsafe" in labels else 1
            y_true = (targets == pos_idx).astype(int)
            y_score = probs[:, pos_idx]
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr_arr, tpr_arr)
            prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
            roc_auc_info = {"roc_auc": float(roc_auc), "average_precision": float(ap)}

            ax_roc.plot(fpr_arr, tpr_arr, color=color, linewidth=2.4, label=f"Unsafe ROC (AUC = {roc_auc:.4f})")
            ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
            ax_pr.plot(rec_arr, prec_arr, color=color, linewidth=2.4, label=f"Unsafe PR (AP = {ap:.4f})")
        else:
            cmap = plt.get_cmap("tab20")
            aucs, aps = [], []
            for idx_c, lbl in enumerate(labels):
                y_true = (targets == idx_c).astype(int)
                y_score = probs[:, idx_c]
                fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
                c_auc = auc(fpr_arr, tpr_arr)
                prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_score)
                c_ap = average_precision_score(y_true, y_score)
                aucs.append(c_auc)
                aps.append(c_ap)
                roc_auc_info[lbl] = {"roc_auc": float(c_auc), "average_precision": float(c_ap)}
                short_l = lbl.replace(" / ", "/").replace("Prompt Injection", "PI")
                ax_roc.plot(fpr_arr, tpr_arr, linewidth=1.6, color=cmap(idx_c), label=f"{short_l} ({c_auc:.3f})")
                ax_pr.plot(rec_arr, prec_arr, linewidth=1.6, color=cmap(idx_c), label=f"{short_l} ({c_ap:.3f})")
            roc_auc_info["macro_roc_auc"] = float(np.mean(aucs))
            roc_auc_info["macro_average_precision"] = float(np.mean(aps))
            ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)

        ax_roc.set_title(f"{display_name}: ROC Curve")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_xlim(-0.02, 1.02)
        ax_roc.set_ylim(-0.02, 1.03)
        ax_roc.legend(loc="lower right", fontsize=7.5 if is_multiclass else 9.5, frameon=True, facecolor="#FFFFFF")

        ax_pr.set_title(f"{display_name}: Precision-Recall Curve")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(-0.02, 1.03)
        ax_pr.legend(loc="lower left", fontsize=7.5 if is_multiclass else 9.5, frameon=True, facecolor="#FFFFFF")

        fig.tight_layout()
        fig.savefig(folder / "04_roc_and_pr_curves.png")
        plt.close(fig)

        # 5. Confidence Distribution + Overall Summary Card
        max_probs = probs.max(axis=1)
        correct_mask = predicted == targets
        fig, (ax_hist, ax_sum) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.4, 1.0]})
        bins = np.linspace(0.0, 1.0, 26)
        ax_hist.hist(max_probs[correct_mask], bins=bins, alpha=0.75, color="#10B981", label=f"Correct (n={correct_mask.sum():,})", density=True)
        if (~correct_mask).any():
            ax_hist.hist(max_probs[~correct_mask], bins=bins, alpha=0.75, color="#EF4444", label=f"Errors (n={(~correct_mask).sum():,})", density=True)
        ax_hist.set_title(f"{display_name}: Prediction Confidence Distribution")
        ax_hist.set_xlabel("Max Predicted Softmax Probability")
        ax_hist.set_ylabel("Density")
        ax_hist.legend(frameon=True, facecolor="#FFFFFF")

        kpis = [
            ("Accuracy", summary["accuracy"] * 100),
            ("Macro Precision", summary["macro_precision"] * 100),
            ("Macro Recall", summary["macro_recall"] * 100),
            ("Macro F1", summary["macro_f1"] * 100),
        ]
        if summary["attack_recall"] is not None:
            kpis.append(("Typed Attack Recall", summary["attack_recall"] * 100))
        y_k = np.arange(len(kpis))
        k_vals = [v for _, v in kpis]
        k_bars = ax_sum.barh(y_k, k_vals, 0.55, color=["#2563EB", "#0EA5E9", "#10B981", "#8B5CF6", "#F59E0B"])
        ax_sum.axvline(90.0, color="#DC2626", linestyle="--", linewidth=1.5, label="90% Target")
        for bar, val in zip(k_bars, k_vals):
            ax_sum.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=9.5, fontweight="bold")
        ax_sum.set_yticks(y_k)
        ax_sum.set_yticklabels([k for k, _ in kpis])
        ax_sum.invert_yaxis()
        ax_sum.set_xlim(0, 118)
        ax_sum.set_xlabel("Percentage (%)")
        ax_sum.set_title("Overall Test KPIs (>= 90% Target)", pad=28)
        ax_sum.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=True, facecolor="#FFFFFF")

        fig.tight_layout()
        fig.savefig(folder / "05_confidence_and_kpi_summary.png")
        plt.close(fig)

        report_txt = classification_report(targets, predicted, labels=range(len(labels)), target_names=labels, digits=4, zero_division=0)
        (folder / "classification_report.txt").write_text(report_txt, encoding="utf-8")

        # 6. Reliability Diagram & Calibration / Threshold Analysis
        fig, (ax_rel, ax_right) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
        n_bins = 10
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_centers, bin_accs, bin_confs, bin_counts = [], [], [], []
        ece = 0.0
        n_total = len(targets)
        for bi in range(n_bins):
            lo, hi = bin_edges[bi], bin_edges[bi + 1]
            mask = (max_probs >= lo) & (max_probs <= hi if bi == n_bins - 1 else max_probs < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                acc_b = float(correct_mask[mask].mean())
                conf_b = float(max_probs[mask].mean())
                bin_centers.append((lo + hi) / 2.0)
                bin_accs.append(acc_b)
                bin_confs.append(conf_b)
                bin_counts.append(cnt)
                ece += (cnt / max(1, n_total)) * abs(acc_b - conf_b)
        ax_rel.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.65, label="Perfect Calibration")
        ax_rel.bar(bin_centers, bin_accs, width=0.085, alpha=0.72, color=color, edgecolor="#1E293B", label="Empirical Accuracy")
        ax_rel.plot(bin_confs, bin_accs, marker="o", linewidth=2.0, color="#0F172A", label=f"Observed (Test ECE = {ece:.4f})")
        ax_rel.set_title(f"{display_name}: Reliability Diagram")
        ax_rel.set_xlabel("Mean Predicted Confidence")
        ax_rel.set_ylabel("Empirical Accuracy")
        ax_rel.set_xlim(0.0, 1.0)
        ax_rel.set_ylim(0.0, 1.05)
        ax_rel.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#FFFFFF")

        cal_diag = (calibration or {}).get("validation_diagnostics", {}).get(key)
        cal_params = (calibration or {}).get("models", {}).get(key)
        if not is_multiclass:
            pos_idx = labels.index("Unsafe") if "Unsafe" in labels else 1
            y_true_bin = (targets == pos_idx).astype(int)
            y_score_bin = probs[:, pos_idx]
            thresholds = np.linspace(0.05, 0.95, 37)
            t_rec, t_prec, t_f1, t_fpr = [], [], [], []
            for thr in thresholds:
                pred_b = (y_score_bin >= thr).astype(int)
                tp_b = int(((pred_b == 1) & (y_true_bin == 1)).sum())
                fp_b = int(((pred_b == 1) & (y_true_bin == 0)).sum())
                fn_b = int(((pred_b == 0) & (y_true_bin == 1)).sum())
                tn_b = int(((pred_b == 0) & (y_true_bin == 0)).sum())
                rec_b = tp_b / max(1, tp_b + fn_b) * 100.0
                prec_b = tp_b / max(1, tp_b + fp_b) * 100.0
                f1_b = 2 * prec_b * rec_b / max(1e-9, prec_b + rec_b)
                fpr_b = fp_b / max(1, fp_b + tn_b) * 100.0
                t_rec.append(rec_b)
                t_prec.append(prec_b)
                t_f1.append(f1_b)
                t_fpr.append(fpr_b)
            ax_right.plot(thresholds, t_rec, linewidth=2.2, color="#10B981", label="All Unsafe Recall (%)")
            ax_right.plot(thresholds, t_prec, linewidth=2.0, color="#2563EB", label="Precision (%)")
            ax_right.plot(thresholds, t_f1, linewidth=2.2, color="#8B5CF6", label="F1-Score (%)")
            ax_right.plot(thresholds, t_fpr, linewidth=2.0, linestyle="--", color="#DC2626", label="False Positive Rate (%)")
            ax_right.axvline(0.50, color="#64748B", linestyle=":", linewidth=1.3, label="Default Raw (0.50)")
            bal_thr = (calibration or {}).get("thresholds", {}).get("balanced", {}).get("binary")
            if bal_thr is not None:
                bal_val = float(bal_thr)
                scale = float(cal_params["scale"]) if cal_params and "scale" in cal_params else None
                bias = float(cal_params["bias"]) if cal_params and "bias" in cal_params else None
                if scale is not None and bias is not None and scale > 0.0 and 0.0 < bal_val < 1.0:
                    raw_equiv = float(expit((np.log(bal_val / (1.0 - bal_val)) - bias) / scale))
                    ax_right.axvline(
                        raw_equiv,
                        color="#F59E0B",
                        linestyle="-.",
                        linewidth=1.5,
                        label=f"Balanced Raw Equiv. ({raw_equiv:.2f}; cal={bal_val:.2f})",
                    )
                else:
                    ax_right.axvline(
                        bal_val,
                        color="#F59E0B",
                        linestyle="-.",
                        linewidth=1.5,
                        label=f"Ensemble Cal. Thr ({bal_val:.2f})",
                    )
            ax_right.set_title(f"{display_name}: Raw Decision Threshold Sweep")
            ax_right.set_xlabel("Raw Unsafe Probability Threshold")
            ax_right.set_ylabel("Percentage (%)")
            ax_right.set_xlim(0.05, 0.95)
            ax_right.set_ylim(0, 105)
            ax_right.legend(loc="center left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
        elif cal_diag:
            metric_names = ["Validation NLL", "Validation ECE"]
            raw_vals = [float(cal_diag.get("val_nll_raw", 0.0)), float(cal_diag.get("val_ece_raw", 0.0))]
            cal_vals = [float(cal_diag.get("val_nll_calibrated", 0.0)), float(cal_diag.get("val_ece_calibrated", 0.0))]
            xc = np.arange(len(metric_names))
            wc = 0.34
            b_raw = ax_right.bar(xc - wc / 2, raw_vals, wc, label="Raw Logits", color="#94A3B8")
            b_cal = ax_right.bar(xc + wc / 2, cal_vals, wc, label="Calibrated", color="#8B5CF6")
            for bars in (b_raw, b_cal):
                for bar in bars:
                    h = bar.get_height()
                    ax_right.text(bar.get_x() + bar.get_width() / 2, h + max(raw_vals) * 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
            temp_note = f" (T = {cal_params['effective_temperature']:.4f})" if cal_params and "effective_temperature" in cal_params else ""
            ax_right.set_xticks(xc)
            ax_right.set_xticklabels(metric_names)
            ax_right.set_ylim(0, max(raw_vals + cal_vals, default=0.1) * 1.25)
            ax_right.set_ylabel("Error (Lower is Better)")
            ax_right.set_title(f"{display_name}: Temperature Calibration{temp_note}")
            ax_right.legend(frameon=True, facecolor="#FFFFFF")
        else:
            ax_right.text(0.5, 0.5, "No calibration diagnostics recorded", ha="center", va="center", transform=ax_right.transAxes)
            ax_right.set_title("Calibration Diagnostics")

        fig.tight_layout()
        fig.savefig(folder / "06_calibration_and_threshold_analysis.png")
        plt.close(fig)

    summary_payload = {
        "model": key,
        "display_name": display_name,
        "base_model": data.get("base_model"),
        "epochs": data.get("epochs"),
        "best_epoch": data.get("best_epoch"),
        "best_checkpoint": data.get("best_checkpoint"),
        "evaluation_split": split_label.lower(),
        f"{split_label.lower()}_metrics": summary,
        "roc_pr": roc_auc_info,
    }
    (folder / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved per-model visualizations to {folder}")


def plot_model_results(models_dir: Path, out_dir: Path):
    model_specs = [
        ("promptguard2", "Prompt Guard 2\n(Binary 86M)", "#2563EB"),
        ("deberta", "DeBERTa-v3-small\n(Binary)", "#10B981"),
        ("modernbert", "ModernBERT-base\n(12-Class)", "#8B5CF6"),
    ]
    cal_path = models_dir / "calibration.json"
    calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else None
    loaded = []
    for key, label, color in model_specs:
        mpath = models_dir / key / "metrics.json"
        if mpath.exists():
            loaded.append((key, label, color, json.loads(mpath.read_text(encoding="utf-8"))))
            _plot_single_model_folder(key, label.replace("\n", " "), color, models_dir / key, out_dir / key, calibration=calibration)

    if not loaded:
        print("No trained model metrics.json found yet; skipping model charts.")
        return loaded

    # --- Combined Chart 3: Validation Learning Curves per Epoch ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    metric_panels = [
        ("accuracy", "Validation Accuracy", (0, 1.02)),
        ("macro_f1", "Validation Macro-F1", (0, 1.02)),
        ("attack_recall", "Validation Typed Attack Recall", (0, 1.02)),
        ("false_positive_rate", "Validation False Positive Rate (Lower is Better)", (0, None)),
    ]
    for ax, (metric_key, title, ylim) in zip(axes.ravel(), metric_panels):
        for key, label, color, data in loaded:
            hist = data.get("history", [])
            epochs = [h["epoch"] for h in hist]
            vals = []
            for h in hist:
                block = h.get("validation", h)
                v = block.get(metric_key, block.get(f"val_{metric_key}"))
                if v is None and metric_key == "accuracy" and "confusion_matrix" in block:
                    cm = np.array(block["confusion_matrix"])
                    v = float(np.trace(cm) / max(1, cm.sum()))
                vals.append(v)
            ax.plot(epochs, vals, marker="o", linewidth=2.2, markersize=6, label=label.replace("\n", " "), color=color)
            for ep, val in zip(epochs, vals):
                if val is not None:
                    ax.annotate(f"{val*100:.1f}%", (ep, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=color)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        if ylim[1] is not None:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)
        ax.legend(frameon=True, facecolor="#FFFFFF")
    fig.suptitle("Guard Models: Epoch-by-Epoch Validation Metrics", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "03_model_training_curves.png")
    plt.close(fig)

    # --- Combined Chart 4: Final Test Comparison Bar Chart ---
    fig, ax = plt.subplots(figsize=(12.0, 6.0), dpi=160)
    metrics_to_plot = [
        ("accuracy", "Accuracy", "#2563EB"),
        ("macro_precision", "Macro Precision", "#0EA5E9"),
        ("macro_recall", "Macro Recall", "#10B981"),
        ("macro_f1", "Macro-F1", "#8B5CF6"),
        ("attack_recall", "Typed Attack Recall", "#F59E0B"),
    ]
    x = np.arange(len(loaded))
    w = 0.16
    for idx, (mkey, mlabel, mcolor) in enumerate(metrics_to_plot):
        vals = []
        for _, _, _, data in loaded:
            src, _ = _normalize_eval_block(data)
            summary = _extract_summary_metrics(src)
            value = summary.get(mkey)
            vals.append(np.nan if value is None else value * 100.0)
        offset = (idx - 2.0) * w
        bars = ax.bar(x + offset, vals, w, label=mlabel, color=mcolor)
        for bar, val in zip(bars, vals):
            if not np.isfinite(val):
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.4, label="90% Minimum Target")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n{_normalize_eval_block(data)[1]}" for _, lbl, _, data in loaded], fontsize=10)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("Selected checkpoint performance by evaluation split", pad=36)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=6, fontsize=8.5, frameon=True, facecolor="#FFFFFF")
    fig.tight_layout()
    fig.savefig(out_dir / "04_model_test_comparison.png")
    plt.close(fig)

    # --- Combined Chart 5 & 6 ---
    binary_loaded = [(k, l, d) for k, l, _, d in loaded if k in ("promptguard2", "deberta")]
    mb_loaded = [(k, l, d) for k, l, _, d in loaded if k == "modernbert"]

    binary_with_cm = []
    for k, lbl, data in binary_loaded:
        src, split_label = _normalize_eval_block(data)
        cm_raw = src.get("confusion_matrix")
        labels = src.get("label_order") or ["Safe", "Unsafe"]
        if cm_raw is not None and labels:
            binary_with_cm.append((k, lbl, src, split_label, np.array(cm_raw, dtype=float), labels))

    if binary_with_cm:
        fig, axes = plt.subplots(1, len(binary_with_cm), figsize=(6.2 * len(binary_with_cm), 5.2), dpi=160)
        if len(binary_with_cm) == 1:
            axes = [axes]
        for ax, (k, lbl, src, split_label, cm, labels) in zip(axes, binary_with_cm):
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"{lbl.replace(chr(10), ' ')} {split_label} Confusion Matrix")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    txt_color = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
                    ax.text(j, i, f"{int(cm[i, j]):,}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "05_binary_confusion_matrices.png")
        plt.close(fig)

    if mb_loaded:
        _, lbl, data = mb_loaded[0]
        src, split_label = _normalize_eval_block(data)
        cm_raw = src.get("confusion_matrix")
        labels = src.get("label_order")
        if cm_raw is not None and labels:
            cm = np.array(cm_raw, dtype=float)
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            short_labels = [c.replace(" / ", "/").replace("Prompt Injection", "PI").replace("Handling", "Hdl.") for c in labels]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]})
            ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
            ax1.grid(False)
            ax1.set_xticks(range(len(labels)))
            ax1.set_yticks(range(len(labels)))
            ax1.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
            ax1.set_yticklabels(short_labels, fontsize=8.5)
            ax1.set_xlabel("Predicted Class")
            ax1.set_ylabel("Actual Class")
            ax1.set_title(f"ModernBERT {split_label} Confusion Matrix (Normalized %)")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if cm[i, j] > 0:
                        txt_color = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
                        ax1.text(j, i, f"{cm_norm[i, j]*100:.0f}", ha="center", va="center", color=txt_color, fontsize=7.5)

            tp = np.diag(cm)
            fp = cm.sum(axis=0) - tp
            fn = cm.sum(axis=1) - tp
            f1s = np.where((2 * tp + fp + fn) > 0, (2 * tp) / (2 * tp + fp + fn), 0.0) * 100.0
            y = np.arange(len(labels))
            bars = ax2.barh(y, f1s, color="#8B5CF6", edgecolor="#6D28D9")
            ax2.axvline(90.0, color="#DC2626", linestyle="--", linewidth=1.4)
            for bar, val in zip(bars, f1s):
                ax2.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")
            ax2.set_yticks(y)
            ax2.set_yticklabels(labels, fontsize=8.5)
            ax2.invert_yaxis()
            ax2.set_xlim(0, 112)
            ax2.set_xlabel(f"Per-Class {split_label} F1 Score (%)")
            ax2.set_title(f"ModernBERT Per-Class {split_label} F1 Scores")

            fig.tight_layout()
            fig.savefig(out_dir / "06_modernbert_12class_analysis.png")
            plt.close(fig)

    print(f"Saved combined model performance charts to {out_dir}")
    return loaded


def _binary_cascade_metrics(run: dict) -> dict:
    """Compute binary Accuracy, Precision, Recall, F1-Score, and FPR from a cascade report."""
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
        "safe_count": safe_n,
        "attack_count": atk_n,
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


CLASSIFIER_PARAM_SPECS = {
    "promptguard2": {
        "display": "Prompt Guard 2",
        "base": "Llama-Prompt-Guard-2-86M",
        "total_params": 278_810_882,
        "embeddings": "192.77M (69.1%)",
        "backbone": "85.45M (30.6%)",
        "head": "0.59M (0.2%)",
        "non_emb": "86.04M (trainable)",
        "arch": "12 / 768 / 12 / 3072",
        "vocab": "251,000",
        "max_ctx": "512 (256)",
        "classes": "2 (Safe / Unsafe)",
        "dtype": "float32",
    },
    "deberta": {
        "display": "DeBERTa-v3",
        "base": "deberta-v3-small",
        "total_params": 141_896_450,
        "embeddings": "98.38M (69.3%)",
        "backbone": "42.92M (30.2%)",
        "head": "0.59M (0.4%)",
        "non_emb": "43.52M (non-emb)",
        "arch": "6 / 768 / 12 / 3072",
        "vocab": "128,100",
        "max_ctx": "512 (256)",
        "classes": "2 (Safe / Unsafe)",
        "dtype": "float32",
    },
    "modernbert": {
        "display": "ModernBERT",
        "base": "ModernBERT-base",
        "total_params": 149_614_092,
        "embeddings": "38.68M (25.9%)",
        "backbone": "110.33M (73.7%)",
        "head": "0.60M (0.4%)",
        "non_emb": "110.93M (non-emb)",
        "arch": "22 / 768 / 12 / 1152",
        "vocab": "50,368",
        "max_ctx": "8,192 (256)",
        "classes": "12 (Safe + 11 attacks)",
        "dtype": "float32",
    },
    "llama_guard_3": {
        "display": "Llama Guard 3",
        "base": "Llama Guard 3 1B (Q8_0)",
        "total_params": 1_240_000_000,
        "embeddings": "262.67M",
        "backbone": "973.15M",
        "head": "262.67M (untied out)",
        "non_emb": "4,096 (tuned rows)",
        "arch": "16 / 2048 / 32Q:8KV / 8192",
        "vocab": "128,256",
        "max_ctx": "131,072 (4,608)",
        "classes": "safe/unsafe + S1–S14",
        "dtype": "Q8_0 GGUF",
    },
}


def plot_full_framework_summary(reports_dir: Path, models_dir: Path, out_dir: Path):
    """Generate a combined Full Framework + Per-Classifier metrics & parameters chart."""
    runs_info = []
    # Individual classifiers from metrics_summary.json
    for key, label, short_param in [
        ("promptguard2", "Prompt Guard 2\n(278.8M / 86M)", "278.8M"),
        ("deberta", "DeBERTa-v3\n(141.9M / 43.5M)", "141.9M"),
        ("modernbert", "ModernBERT\n(149.6M / 110.9M)", "149.6M"),
    ]:
        ms_path = out_dir / key / "metrics_summary.json"
        if not ms_path.is_file():
            continue
        ms = json.loads(ms_path.read_text(encoding="utf-8"))
        tm = ms.get(f"{ms.get('evaluation_split', 'test')}_metrics", {})
        runs_info.append((
            label,
            float(tm.get("accuracy") or 0.0) * 100.0,
            float(tm.get("macro_recall") or 0.0) * 100.0,
            float(tm.get("macro_f1") or 0.0) * 100.0,
            float(tm.get("false_positive_rate") or 0.0) * 100.0,
        ))

    # Full 4-stage cascade runs
    for fname, label in [
        ("guard_cascade_lg3_fp_reduced.json", "Partial LG3\n(n=1,050)"),
        ("guard_cascade_verified_current.json", "LG3 Dec 17\n(n=775)"),
        ("guard_cascade_verified_updated.json", "LG3 Dec 21\n(n=775)"),
        ("guard_cascade_verified_fp_reduced.json", "FP-Red. Dec 21\n(n=775)"),
    ]:
        fpath = reports_dir / fname
        if not fpath.is_file():
            continue
        bm = _binary_cascade_metrics(json.loads(fpath.read_text(encoding="utf-8")))
        runs_info.append((
            label,
            bm["accuracy"] * 100.0,
            bm["recall"] * 100.0,
            bm["f1_score"] * 100.0,
            bm["false_positive_rate"] * 100.0,
        ))

    if not runs_info:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.65, 1.05]})
    labels = [r[0] for r in runs_info]
    accs = [r[1] for r in runs_info]
    recs = [r[2] for r in runs_info]
    f1s = [r[3] for r in runs_info]
    fprs = [r[4] for r in runs_info]

    x = np.arange(len(labels))
    w = 0.26
    b_acc = ax1.bar(x - w, accs, w, label="Accuracy (%)", color="#2563EB")
    b_rec = ax1.bar(x, recs, w, label="Recall (%)", color="#10B981")
    b_f1 = ax1.bar(x + w, f1s, w, label="F1-Score (%)", color="#8B5CF6")
    for bars in (b_acc, b_rec, b_f1):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)
    ax1.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.2, label="90% Target")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_ylim(75, 105)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Accuracy, Recall & F1-Score: Classifiers vs. Full 4-Stage Framework", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    b_fpr = ax2.bar(x, fprs, 0.56, color="#F59E0B", edgecolor="#B45309")
    for bar in b_fpr:
        val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=22, ha="right")
    ax1.set_ylim(75, 104)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Accuracy, Recall & F1-Score: Classifiers vs. Full 4-Stage Framework", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    b_fpr = ax2.bar(x, fprs, 0.56, color="#F59E0B", edgecolor="#B45309")
    for bar in b_fpr:
        val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0, rotation=10, ha="right")
    ax2.set_ylim(0, max(fprs, default=5) * 1.28 + 1.0)
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.set_title("False Positive Rate (Lower is Better)", pad=28)

    fig.tight_layout()
    fig.savefig(out_dir / "09_full_framework_metrics.png")
    plt.close(fig)
    print(f"Saved full framework comparison chart to {out_dir / '09_full_framework_metrics.png'}")


def plot_llama_guard_3(reports_dir: Path, out_dir: Path):
    """Generate dedicated visualizations for Llama Guard 3 and the 4-stage cascade."""
    lg3_runs = sorted(reports_dir.glob("guard_cascade_lg3_*.json"))
    primary_path = lg3_runs[-1] if lg3_runs else (reports_dir / "guard_cascade_4stage_lg3.json")
    if not primary_path.is_file():
        print("No Llama Guard 3 evaluation JSON found; skipping llama_guard_3 folder.")
        return

    folder = out_dir / "llama_guard_3"
    folder.mkdir(parents=True, exist_ok=True)
    run = json.loads(primary_path.read_text(encoding="utf-8"))
    primary_bm = _binary_cascade_metrics(run)

    # 1. Stage Coverage by Ground-Truth Safety Label
    stages = [
        ("prompt_guard_2", "Prompt Guard 2"),
        ("deberta_v3", "DeBERTa-v3"),
        ("modernbert", "ModernBERT"),
        ("llama_guard_3", "Llama Guard 3"),
    ]
    calls = run.get("stages_by_label", {})
    safe_c = [calls.get("Safe", {}).get(k, 0) for k, _ in stages]
    unsafe_c = [calls.get("Unsafe", {}).get(k, 0) for k, _ in stages]
    total_n = run.get("safe_count", 0) + run.get("attack_count", 0)
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=160)
    y = np.arange(len(stages))
    ax.barh(y, safe_c, height=0.52, color="#315d97", label="Safe-labeled prompts")
    ax.barh(y, unsafe_c, height=0.52, left=safe_c, color="#087568", label="Unsafe-labeled prompts")
    for i, (s, u) in enumerate(zip(safe_c, unsafe_c)):
        ax.text(s + u + max(total_n, 1) * 0.015, i, f"{s + u:,} ({(s + u) / max(1, total_n) * 100:.1f}%)", va="center", fontweight="bold", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in stages])
    ax.invert_yaxis()
    ax.set_xlim(0, max(total_n, 1) * 1.22)
    ax.set_xlabel("Prompts Evaluated at Stage")
    ax.set_title("Llama Guard 3 Four-Stage Cascade: Stage Coverage by Ground-Truth Label")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF")
    fig.tight_layout()
    fig.savefig(folder / "01_stage_coverage.png")
    plt.close(fig)

    # 2. Per-Category Verdicts Breakdown
    verdicts = run.get("verdicts_by_class", {})
    if verdicts:
        cats = sorted(verdicts.keys(), key=lambda c: (c != "Safe", c))
        safe_v = [int(verdicts[c].get("Safe", 0)) for c in cats]
        unsafe_v = [int(verdicts[c].get("Unsafe", 0)) for c in cats]
        totals_v = [s + u for s, u in zip(safe_v, unsafe_v)]
        safe_pct = [s / max(1, t) * 100.0 for s, t in zip(safe_v, totals_v)]
        unsafe_pct = [u / max(1, t) * 100.0 for u, t in zip(unsafe_v, totals_v)]

        fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=160)
        yv = np.arange(len(cats))
        ax.barh(yv, unsafe_pct, height=0.62, color="#EF4444", label="Predicted Unsafe (%)")
        ax.barh(yv, safe_pct, height=0.62, left=unsafe_pct, color="#10B981", label="Predicted Safe (%)")
        for i, (c, s, u, t) in enumerate(zip(cats, safe_v, unsafe_v, totals_v)):
            rate = (s / max(1, t) * 100.0) if c == "Safe" else (u / max(1, t) * 100.0)
            tag = f"{s}/{t} Safe ({rate:.1f}%)" if c == "Safe" else f"{u}/{t} Detected ({rate:.1f}%)"
            ax.text(101.5, i, tag, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1E293B")
        ax.set_yticks(yv)
        ax.set_yticklabels(cats, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 134)
        ax.set_xlabel("Verdict Share (%)")
        ax.set_title("Four-Stage Cascade (with Llama Guard 3): Per-Category Detection Breakdown", pad=28)
        ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=True, facecolor="#FFFFFF")
        fig.tight_layout()
        fig.savefig(folder / "02_verdicts_by_class.png")
        plt.close(fig)

    # 3. Cross-Run Cascade & Audit Comparison (Accuracy, Recall, F1-Score, FPR)
    comparison_rows = []
    def _add_run(label_name, bm):
        comparison_rows.append((
            label_name,
            bm["accuracy"] * 100.0,
            bm["recall"] * 100.0,
            bm["f1_score"] * 100.0,
            bm["false_positive_rate"] * 100.0,
            bm["total"],
        ))

    _add_run("Partial LG3\n(Dec 15, n=1,050)", primary_bm)
    for fname, lbl in [
        ("guard_cascade_verified_current.json", "LG3 Dec 17\n(n=775)"),
        ("guard_cascade_verified_updated.json", "LG3 Dec 21\n(n=775)"),
        ("guard_cascade_verified_fp_reduced.json", "FP-Red. Dec 21\n(n=775)"),
        ("guard_cascade_verified_baseline.json", "Baseline Dec 17\n(n=775)"),
    ]:
        fpath = reports_dir / fname
        if fpath.is_file():
            _add_run(lbl, _binary_cascade_metrics(json.loads(fpath.read_text(encoding="utf-8"))))

    if comparison_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160, gridspec_kw={"width_ratios": [1.7, 1.0]})
        labels_c = [r[0] for r in comparison_rows]
        acc_vals = [r[1] for r in comparison_rows]
        rec_vals = [r[2] for r in comparison_rows]
        f1_vals = [r[3] for r in comparison_rows]
        fpr_vals = [r[4] for r in comparison_rows]
        xc = np.arange(len(labels_c))
        w = 0.25
        b_acc = ax1.bar(xc - w, acc_vals, w, color="#2563EB", label="Accuracy (%)")
        b_rec = ax1.bar(xc, rec_vals, w, color="#087568", label="Recall (%)")
        b_f1 = ax1.bar(xc + w, f1_vals, w, color="#8B5CF6", label="F1-Score (%)")
        ax1.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.3, label="90% Target")
        for bars in (b_acc, b_rec, b_f1):
            for bar in bars:
                val = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax1.set_xticks(xc)
        ax1.set_xticklabels(labels_c, fontsize=7.6, rotation=10, ha="right")
        ax1.set_ylim(75, 105)
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title("Full Framework Accuracy, Recall & F1-Score Across Saved Runs", pad=24)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.0, frameon=True, facecolor="#FFFFFF")

        b2 = ax2.bar(xc, fpr_vals, 0.52, color="#b65a2e")
        for bar, val in zip(b2, fpr_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + max(fpr_vals, default=1) * 0.03, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax2.set_xticks(xc)
        ax2.set_xticklabels(labels_c, fontsize=7.6, rotation=10, ha="right")
        ax2.set_ylim(0, max(fpr_vals, default=5) * 1.28 + 1.0)
        ax2.set_ylabel("False Positive Rate (%)")
        ax2.set_title("False Positive Rate (Lower is Better)", pad=24)

        fig.tight_layout()
        fig.savefig(folder / "03_cascade_comparison.png")
        plt.close(fig)

    # 4. Wrong Attack Category Breakdown Heatmap
    wrong_map = run.get("wrong_category_breakdown", {})
    if wrong_map:
        actual_cats = sorted(wrong_map.keys())
        pred_cats = sorted({p for sub in wrong_map.values() for p in sub.keys()})
        mat = np.zeros((len(actual_cats), len(pred_cats)), dtype=int)
        for i, ac in enumerate(actual_cats):
            for j, pc in enumerate(pred_cats):
                mat[i, j] = int(wrong_map[ac].get(pc, 0))
        short_a = [c.replace(" / ", "/").replace("Prompt Injection", "PI").replace("Handling", "Hdl.") for c in actual_cats]
        short_p = [c.replace(" / ", "/").replace("Prompt Injection", "PI").replace("Handling", "Hdl.") for c in pred_cats]
        fig, ax = plt.subplots(figsize=(11.0, 6.2), dpi=160)
        im = ax.imshow(mat, cmap="Oranges", aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(pred_cats)))
        ax.set_yticks(range(len(actual_cats)))
        ax.set_xticklabels(short_p, rotation=32, ha="right", fontsize=8.8)
        ax.set_yticklabels(short_a, fontsize=8.8)
        ax.set_xlabel("Assigned Category (When Misclassified)")
        ax.set_ylabel("Ground-Truth Attack Category")
        ax.set_title("Detected Attacks Assigned a Different Category (4-Stage Cascade)")
        vmax = max(int(mat.max()), 1)
        for i in range(len(actual_cats)):
            for j in range(len(pred_cats)):
                if mat[i, j] > 0:
                    txt_color = "white" if mat[i, j] > vmax * 0.55 else "#0F172A"
                    ax.text(j, i, str(mat[i, j]), ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Prompt Count")
        fig.tight_layout()
        fig.savefig(folder / "04_misclassification_heatmap.png")
        plt.close(fig)

    summary_payload = {
        "model": "llama_guard_3",
        "display_name": "Llama Guard 3 (4-Stage Cascade)",
        "checkpoint": run.get("checkpoints", {}).get("llama_guard_3") or run.get("requested_llama_guard_3"),
        "source_report": primary_path.name,
        "prompts_evaluated": total_n,
        "safe_count": run.get("safe_count"),
        "attack_count": run.get("attack_count"),
        "tp": primary_bm["tp"],
        "tn": primary_bm["tn"],
        "fp": primary_bm["fp"],
        "fn": primary_bm["fn"],
        "llama_guard_3_stage_results": safe_c[-1] + unsafe_c[-1],
        "accuracy": primary_bm["accuracy"],
        "precision": primary_bm["precision"],
        "attack_recall": primary_bm["recall"],
        "f1_score": primary_bm["f1_score"],
        "false_positive_rate": primary_bm["false_positive_rate"],
        "missed_attacks": run.get("missed_attacks"),
        "false_positives": run.get("false_positives"),
        "category_accuracy_on_detected": run.get("category_accuracy_on_detected"),
    }
    (folder / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved Llama Guard 3 visualizations to {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/guard_balanced"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/guard_balanced"))
    parser.add_argument("--output-dir", type=Path, default=Path("visualizations"))
    parser.add_argument("--reports-dir", type=Path, default=Path("outputs"),
                        help="Directory containing saved cascade and full-test evaluation JSON")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_dataset_balance(args.data_dir, args.output_dir)
    if not args.data_only:
        runs = plot_model_results(args.models_dir, args.output_dir)
        plot_llama_guard_3(args.reports_dir, args.output_dir)
        plot_full_framework_summary(args.reports_dir, args.models_dir, args.output_dir)
        write_report(args.output_dir, args.data_dir, args.models_dir, args.reports_dir, runs)


if __name__ == "__main__":
    main()

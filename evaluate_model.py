"""
HAM10000 Skin Lesion Classifier — Comprehensive Evaluation Script
=================================================================
Loads a trained checkpoint and runs a full diagnostic evaluation suite:

  ✓ Overall accuracy, balanced accuracy
  ✓ Per-class Precision / Recall / F1
  ✓ Macro & Weighted averages
  ✓ ROC-AUC (one-vs-rest, per-class + macro)
  ✓ Confusion matrix (raw counts + normalised)
  ✓ Top-K accuracy (k=2, 3)
  ✓ Calibration analysis (Expected Calibration Error)
  ✓ Worst-case sample mining (highest-confidence wrong predictions)
  ✓ Test-Time Augmentation (TTA) for more robust probability estimates
  ✓ Publication-ready plots saved to eval_outputs/

Usage:
  python evaluate_model.py                             # uses val split from training
  python evaluate_model.py --ckpt path/to/ckpt.pth
  python evaluate_model.py --data_dir path/to/dataset --split test  # held-out test set
  python evaluate_model.py --tta 5                    # 5-crop TTA (default: off)
  python evaluate_model.py --no_plots                 # skip matplotlib output

Requirements:
  pip install torch torchvision scikit-learn matplotlib seaborn tqdm pillow
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works on headless servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw): return it

warnings.filterwarnings("ignore", category=UserWarning)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

CLASS_NAMES   = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULLNAME = {
    "akiec": "Actinic Keratoses",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesions",
}
RISK_LEVEL = {
    "akiec": "Pre-malignant",
    "bcc":   "Malignant",
    "bkl":   "Benign",
    "df":    "Benign",
    "mel":   "Malignant",
    "nv":    "Benign",
    "vasc":  "Benign",
}
RISK_COLOR = {
    "Benign": "#22c55e",
    "Pre-malignant": "#f97316",
    "Malignant": "#ef4444",
}

IMG_SIZE = 224
MEAN     = [0.485, 0.456, 0.406]
STD      = [0.229, 0.224, 0.225]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODELS
#
#  Auto-detects which training script produced the checkpoint:
#
#  _OriginalHeadClassifier  — Dropout(0.2) + Linear(1280→7)
#    saved by: train_ham10000.py / train_ham10000_v2.py
#    file format: bare state_dict  →  torch.save(model.state_dict(), "x.pth")
#    typical filenames: efficientnet_ham10000_best.pth / _final.pth
#
#  _ProductionHeadClassifier — BN + Dropout + Linear(1280→512) + GELU + BN + Dropout + Linear
#    saved by: train_ham10000_production.py
#    file format: dict  →  {"model": state_dict, "metrics": {…}, "epoch": N}
#    typical filenames: outputs/checkpoints/best_f1.pth / best_loss.pth
# ─────────────────────────────────────────────────────────────────────────────

class _OriginalHeadClassifier(nn.Module):
    def __init__(self, num_classes: int = 7, dropout: float = 0.2) -> None:
        super().__init__()
        backbone        = models.efficientnet_b0(weights=None)
        self.features   = backbone.features
        self.avgpool    = backbone.avgpool
        in_features     = backbone.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


class _ProductionHeadClassifier(nn.Module):
    def __init__(self, num_classes: int = 7, dropout: float = 0.3) -> None:
        super().__init__()
        backbone        = models.efficientnet_b2(weights=None)
        self.features   = backbone.features
        self.avgpool    = backbone.avgpool
        in_features     = backbone.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


def _detect_head(state: dict) -> str:
    """Return 'production' or 'original' by inspecting state-dict keys."""
    if "classifier.0.weight" in state:   # BatchNorm1d is layer 0 in production head
        return "production"
    return "original"


def load_model(ckpt_path: str, device: torch.device) -> Tuple[nn.Module, dict]:
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Unwrap CheckpointManager format if present
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        meta  = {k: v for k, v in ckpt.items() if k != "model"}
    else:
        state = ckpt      # bare state_dict (original training scripts)
        meta  = {}

    head = _detect_head(state)
    if head == "production":
        model = _ProductionHeadClassifier(num_classes=len(CLASS_NAMES))
        print(f"  Head detected : production  (train_ham10000_production.py)")
    else:
        model = _OriginalHeadClassifier(num_classes=len(CLASS_NAMES))
        print(f"  Head detected : original  (train_ham10000.py / v2)")

    model.load_state_dict(state)
    model.to(device).eval()
    return model, meta


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATA
# ─────────────────────────────────────────────────────────────────────────────

class _SubsetWithPaths(torch.utils.data.Dataset):
    """Subset that also returns the image file path for error analysis."""

    def __init__(self, base: datasets.ImageFolder, indices: List[int],
                 transform) -> None:
        self.base      = base
        self.indices   = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx         = self.indices[i]
        path, label = self.base.samples[idx]
        img         = self.base.loader(path)
        return self.transform(img), label, path


def build_eval_loader(
    data_dir:  str,
    split:     str,         # "val" | "test" | "all"
    val_split: float,
    seed:      int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, datasets.ImageFolder, List[int]]:
    """
    Returns (loader, full_dataset, eval_indices).
    split="val"  → same stratified 20 % used during training (reproducible)
    split="all"  → entire dataset (for when you have a separate held-out test dir)
    """
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    full_dataset = datasets.ImageFolder(root=data_dir)

    if split == "all":
        indices = list(range(len(full_dataset)))
    else:
        labels  = np.array(full_dataset.targets)
        idx_all = np.arange(len(full_dataset))
        sss     = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
        tr_idx, vl_idx = next(sss.split(idx_all, labels))
        indices = vl_idx.tolist() if split == "val" else tr_idx.tolist()

    dataset = _SubsetWithPaths(full_dataset, indices, val_tf)
    loader  = DataLoader(
        dataset,
        batch_size   = batch_size,
        shuffle      = False,
        num_workers  = num_workers,
        pin_memory   = True,
    )
    print(f"Eval split '{split}': {len(indices):,} images from {data_dir}")
    return loader, full_dataset, indices


# ─────────────────────────────────────────────────────────────────────────────
# 4.  INFERENCE  (standard + TTA)
# ─────────────────────────────────────────────────────────────────────────────

_TTA_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),   # slight oversize
    transforms.FiveCrop(IMG_SIZE),                        # 5 deterministic crops
    transforms.Lambda(lambda crops: torch.stack([
        transforms.Normalize(MEAN, STD)(transforms.ToTensor()(c)) for c in crops
    ])),
])

_STANDARD_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    tta_passes: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Returns:
      all_probs  : (N, C) float32 — softmax probabilities
      all_labels : (N,)   int     — ground truth class indices
      all_paths  : [N]    str     — file paths for error analysis
    """
    all_probs:  List[np.ndarray] = []
    all_labels: List[int]        = []
    all_paths:  List[str]        = []

    for batch in tqdm(loader, desc="  Inference", leave=False, dynamic_ncols=True):
        images, labels, paths = batch
        images = images.to(device, non_blocking=True)

        if tta_passes > 0:
            # TTA: average softmax over standard + N random flip/crop passes
            probs_list = []

            # Pass 0: standard centre crop
            logits = model(images)
            probs_list.append(torch.softmax(logits, dim=1))

            # Passes 1..tta_passes: horizontal flip alternation
            for k in range(1, tta_passes + 1):
                aug = torch.flip(images, dims=[3]) if k % 2 == 0 else images
                probs_list.append(torch.softmax(model(aug), dim=1))

            probs = torch.stack(probs_list).mean(0)
        else:
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)

        all_probs .append(probs.cpu().numpy())
        all_labels.extend(labels.tolist())
        all_paths .extend(paths)

    return (
        np.concatenate(all_probs,  axis=0),
        np.array(all_labels, dtype=int),
        all_paths,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5.  METRIC COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    probs:  np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
) -> Dict:
    preds       = probs.argmax(axis=1)
    n_classes   = len(class_names)

    # ── Scalar metrics ──────────────────────────────────────────
    accuracy    = (preds == labels).mean()
    bal_acc     = balanced_accuracy_score(labels, preds)
    macro_f1    = f1_score(labels, preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    top2_acc    = top_k_accuracy_score(labels, probs, k=2, labels=list(range(n_classes)))
    top3_acc    = top_k_accuracy_score(labels, probs, k=3, labels=list(range(n_classes)))

    try:
        macro_auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        per_class_auc = roc_auc_score(
            np.eye(n_classes)[labels], probs, average=None
        )
    except ValueError:
        macro_auc     = float("nan")
        per_class_auc = [float("nan")] * n_classes

    # ── Per-class breakdown ─────────────────────────────────────
    report = classification_report(
        labels, preds,
        target_names = class_names,
        output_dict  = True,
        zero_division = 0,
    )

    # ── Confusion matrices ──────────────────────────────────────
    cm      = confusion_matrix(labels, preds, labels=list(range(n_classes)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    # ── Expected Calibration Error (ECE) ────────────────────────
    ece = _compute_ece(probs, labels, n_bins=10)

    # ── Per-class AP ────────────────────────────────────────────
    labels_oh = np.eye(n_classes)[labels]
    per_class_ap = average_precision_score(labels_oh, probs, average=None)

    return {
        "accuracy":        accuracy,
        "balanced_acc":    bal_acc,
        "macro_f1":        macro_f1,
        "weighted_f1":     weighted_f1,
        "top2_accuracy":   top2_acc,
        "top3_accuracy":   top3_acc,
        "macro_auc":       macro_auc,
        "per_class_auc":   per_class_auc,
        "per_class_ap":    per_class_ap,
        "classification_report": report,
        "confusion_matrix":      cm,
        "confusion_matrix_norm": cm_norm,
        "ece":             ece,
    }


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error — lower is better (0 = perfect calibration)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct     = predictions == labels
    bin_edges   = np.linspace(0, 1, n_bins + 1)
    ece         = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean()
        avg_acc  = correct[mask].mean()
        ece += (mask.sum() / len(labels)) * abs(avg_conf - avg_acc)
    return float(ece)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PRINTING
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(metrics: Dict, class_names: List[str]) -> None:
    sep = "─" * 65

    print(f"\n{'═'*65}")
    print("  EVALUATION SUMMARY")
    print(f"{'═'*65}")
    print(f"  Accuracy              : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
    print(f"  Balanced Accuracy     : {metrics['balanced_acc']:.4f}")
    print(f"  Macro F1              : {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1           : {metrics['weighted_f1']:.4f}")
    print(f"  Top-2 Accuracy        : {metrics['top2_accuracy']:.4f}")
    print(f"  Top-3 Accuracy        : {metrics['top3_accuracy']:.4f}")
    print(f"  ROC-AUC (macro OvR)   : {metrics['macro_auc']:.4f}")
    print(f"  Expected Calib. Error : {metrics['ece']:.4f}  (0=perfect)")

    print(f"\n  {sep}")
    print(f"  {'Class':<10} {'Full Name':<28} {'Risk':<15} {'P':>6} {'R':>6} {'F1':>6} {'AUC':>6} {'AP':>6}")
    print(f"  {sep}")

    rep = metrics["classification_report"]
    for i, cls in enumerate(class_names):
        r    = rep.get(cls, {})
        risk = RISK_LEVEL.get(cls, "?")
        print(
            f"  {cls:<10} {CLASS_FULLNAME.get(cls, cls):<28} {risk:<15} "
            f"{r.get('precision',0):>6.3f} {r.get('recall',0):>6.3f} "
            f"{r.get('f1-score',0):>6.3f} "
            f"{metrics['per_class_auc'][i]:>6.3f} "
            f"{metrics['per_class_ap'][i]:>6.3f}"
        )

    print(f"  {sep}")
    mac = rep.get("macro avg", {})
    wei = rep.get("weighted avg", {})
    print(f"  {'macro avg':<39} {mac.get('precision',0):>6.3f} {mac.get('recall',0):>6.3f} {mac.get('f1-score',0):>6.3f}")
    print(f"  {'weighted avg':<39} {wei.get('precision',0):>6.3f} {wei.get('recall',0):>6.3f} {wei.get('f1-score',0):>6.3f}")
    print(f"{'═'*65}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(
    cm: np.ndarray, cm_norm: np.ndarray, class_names: List[str], out_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, data, fmt, title in [
        (axes[0], cm,      "d",    "Confusion Matrix (Counts)"),
        (axes[1], cm_norm, ".2f",  "Confusion Matrix (Row-Normalised)"),
    ]:
        sns.heatmap(
            data,
            annot   = True,
            fmt     = fmt,
            cmap    = "Blues",
            xticklabels = class_names,
            yticklabels = class_names,
            linewidths  = 0.5,
            ax      = ax,
        )
        ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Predicted",   fontsize=11)
        ax.set_ylabel("True",        fontsize=11)
        ax.tick_params(axis="both",  labelsize=9)

    fig.suptitle("HAM10000 — EfficientNet-B0", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = out_dir / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_roc_curves(
    probs: np.ndarray, labels: np.ndarray, class_names: List[str], out_dir: Path
) -> None:
    n_classes  = len(class_names)
    labels_oh  = np.eye(n_classes)[labels]
    palette    = plt.colormaps["tab10"]

    fig, ax = plt.subplots(figsize=(9, 7))
    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve(labels_oh[:, i], probs[:, i])
        try:
            auc = roc_auc_score(labels_oh[:, i], probs[:, i])
        except ValueError:
            auc = float("nan")
        color = RISK_COLOR.get(RISK_LEVEL.get(cls, "Benign"), "#6b7280")
        ax.plot(fpr, tpr, label=f"{cls} (AUC={auc:.3f})", color=palette(i / max(1, n_classes - 1)), lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curves — One-vs-Rest (per class)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "roc_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_precision_recall_curves(
    probs: np.ndarray, labels: np.ndarray, class_names: List[str], out_dir: Path
) -> None:
    n_classes = len(class_names)
    labels_oh = np.eye(n_classes)[labels]
    palette = plt.colormaps["tab10"]    
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, cls in enumerate(class_names):
        prec, rec, _ = precision_recall_curve(labels_oh[:, i], probs[:, i])
        ap = average_precision_score(labels_oh[:, i], probs[:, i])
        ax.plot(rec, prec, label=f"{cls} (AP={ap:.3f})", color=palette(i / max(1, n_classes - 1)), lw=2)

    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — One-vs-Rest", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "pr_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_per_class_f1(metrics: Dict, class_names: List[str], out_dir: Path) -> None:
    rep = metrics["classification_report"]
    f1s = [rep.get(c, {}).get("f1-score", 0) for c in class_names]
    colors = [RISK_COLOR.get(RISK_LEVEL.get(c, "Benign"), "#6b7280") for c in class_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(class_names, f1s, color=colors, edgecolor="white", height=0.6)
    ax.axvline(metrics["macro_f1"], color="#111827", lw=1.5, ls="--",
               label=f"Macro F1 = {metrics['macro_f1']:.3f}")
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=11)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_title("Per-Class F1 Score", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)

    # Risk legend
    patches = [mpatches.Patch(color=c, label=l) for l, c in RISK_COLOR.items()]
    ax.legend(handles=patches + ax.get_legend_handles_labels()[0],
              fontsize=10, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = out_dir / "per_class_f1.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_calibration(
    probs: np.ndarray, labels: np.ndarray, out_dir: Path
) -> None:
    """Reliability diagram — shows how well model confidence tracks actual accuracy."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct     = (predictions == labels).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Reliability diagram
    ax = axes[0]
    fraction_pos, mean_pred = calibration_curve(correct, confidences, n_bins=10)
    ax.plot(mean_pred, fraction_pos, "s-", color="#3b82f6", lw=2, label="Model")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.6, label="Perfect calibration")
    ax.fill_between(mean_pred, fraction_pos, mean_pred, alpha=0.15, color="#ef4444",
                    label="Calibration gap")
    ax.set_xlabel("Mean Predicted Confidence", fontsize=12)
    ax.set_ylabel("Fraction Correct",          fontsize=12)
    ax.set_title("Reliability Diagram", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Confidence histogram
    ax = axes[1]
    ax.hist(confidences, bins=30, color="#3b82f6", edgecolor="white", alpha=0.85)
    ax.axvline(confidences.mean(), color="#ef4444", lw=2,
               label=f"Mean conf. = {confidences.mean():.3f}")
    ax.set_xlabel("Confidence",  fontsize=12)
    ax.set_ylabel("Count",       fontsize=12)
    ax.set_title("Confidence Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.suptitle(f"Model Calibration  (ECE = {_compute_ece(probs, labels):.4f})",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = out_dir / "calibration.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confidence_distribution_per_class(
    probs: np.ndarray, labels: np.ndarray, class_names: List[str], out_dir: Path
) -> None:
    """Violin plot of top-class confidence, split by correct vs wrong predictions."""
    preds   = probs.argmax(axis=1)
    confs   = probs.max(axis=1)
    correct = preds == labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, mask, title in [
        (axes[0], correct,  "Correct Predictions"),
        (axes[1], ~correct, "Wrong Predictions"),
    ]:
        data_by_class = [confs[(labels == i) & mask] for i in range(len(class_names))]
        data_by_class = [d if len(d) > 0 else np.array([0.0]) for d in data_by_class]
        ax.violinplot(data_by_class, positions=range(len(class_names)),
                      showmedians=True, showextrema=True)
        ax.set_xticks(range(len(class_names)))
        ax.set_xticklabels(class_names, fontsize=10)
        ax.set_ylabel("Top-class Confidence" if ax == axes[0] else "")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Confidence Distribution by Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = out_dir / "confidence_violin.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  ERROR ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def worst_case_errors(
    probs:       np.ndarray,
    labels:      np.ndarray,
    paths:       List[str],
    class_names: List[str],
    top_n:       int = 20,
) -> List[dict]:
    """
    Returns the top_n most confident wrong predictions.
    These are the model's worst failure modes — high-confidence mistakes.
    """
    preds   = probs.argmax(axis=1)
    confs   = probs.max(axis=1)
    wrong   = preds != labels

    wrong_confs = confs[wrong]
    wrong_idx   = np.where(wrong)[0]

    ranked = wrong_idx[np.argsort(wrong_confs)[::-1]][:top_n]

    errors = []
    for idx in ranked:
        errors.append({
            "path":       paths[idx],
            "true_class": class_names[labels[idx]],
            "pred_class": class_names[preds[idx]],
            "confidence": float(confs[idx]),
            "true_prob":  float(probs[idx, labels[idx]]),
            "all_probs":  {c: float(probs[idx, i]) for i, c in enumerate(class_names)},
        })
    return errors


def print_error_analysis(errors: List[dict]) -> None:
    print(f"\n{'═'*65}")
    print(f"  TOP-{len(errors)} MOST CONFIDENT WRONG PREDICTIONS")
    print(f"{'═'*65}")
    print(f"  {'True':<10} {'Predicted':<10} {'Confidence':>12}  {'True Prob':>10}  Path")
    print(f"  {'─'*63}")
    for e in errors[:10]:   # print first 10 to console, rest go to JSON
        fname = Path(e["path"]).name
        print(f"  {e['true_class']:<10} {e['pred_class']:<10} "
              f"{e['confidence']:>11.1%}  {e['true_prob']:>9.1%}  {fname}")
    if len(errors) > 10:
        print(f"  ... (+{len(errors)-10} more in eval_outputs/worst_errors.json)")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 9.  SAVE RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def save_results(
    metrics: Dict,
    errors:  List[dict],
    meta:    dict,
    out_dir: Path,
) -> None:
    """Write a self-contained JSON report and the worst-error list."""
    scalar_metrics = {
        k: (float(v) if isinstance(v, (float, np.floating)) else
            v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in metrics.items()
        if k not in ("confusion_matrix", "confusion_matrix_norm", "classification_report")
    }
    scalar_metrics["per_class_auc"] = [float(x) for x in metrics["per_class_auc"]]
    scalar_metrics["per_class_ap"]  = [float(x) for x in metrics["per_class_ap"]]

    report = {
        "checkpoint_meta": {k: str(v) for k, v in meta.items() if k not in ("optimizer","scheduler","scaler")},
        "metrics":         scalar_metrics,
        "per_class":       metrics["classification_report"],
    }
    with open(out_dir / "eval_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Saved: {out_dir / 'eval_report.json'}")

    with open(out_dir / "worst_errors.json", "w") as f:
        json.dump(errors, f, indent=2)
    print(f"  Saved: {out_dir / 'worst_errors.json'}")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HAM10000 Evaluation Script")
    p.add_argument("--ckpt",        default="outputs/checkpoints/best_f1.pth")
    p.add_argument("--data_dir",    default="skin-cancer-mnist-ham10000/dataset")
    p.add_argument("--split",       default="val",  choices=["val", "train", "all"],
                   help="Which split to evaluate on (default: val)")
    p.add_argument("--val_split",   type=float, default=0.20,
                   help="Val fraction used during training (default: 0.20)")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--tta",         type=int,   default=0,
                   help="TTA passes (0=off, 4 recommended)")
    p.add_argument("--out_dir",     default="eval_outputs")
    p.add_argument("--no_plots",    action="store_true")
    p.add_argument("--device",      default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'═'*65}")
    print("  HAM10000 — MODEL EVALUATION")
    print(f"{'═'*65}")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {args.ckpt}")
    print(f"  Split      : {args.split}")
    print(f"  TTA passes : {args.tta}")
    print(f"  Output dir : {out_dir.resolve()}")

    # ── Load model ────────────────────────────────────────────
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, meta = load_model(str(ckpt_path), device)
    if "metrics" in meta:
        m = meta["metrics"]
        print(f"\n  Checkpoint (training) metrics:")
        print(f"    val_loss={m.get('val_loss','?'):.4f}  "
              f"macro_f1={m.get('macro_f1','?'):.4f}  "
              f"epoch={meta.get('epoch','?')}")

    # ── Load data ─────────────────────────────────────────────
    loader, _, _ = build_eval_loader(
        data_dir    = args.data_dir,
        split       = args.split,
        val_split   = args.val_split,
        seed        = args.seed,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
    )

    # ── Inference ─────────────────────────────────────────────
    t0 = time.time()
    print(f"\n  Running inference{' + TTA' if args.tta else ''}...")
    probs, labels, paths = run_inference(model, loader, device, tta_passes=args.tta)
    print(f"  Completed in {time.time()-t0:.1f}s  ({len(labels):,} samples)")

    # ── Metrics ───────────────────────────────────────────────
    print("\n  Computing metrics...")
    metrics = compute_all_metrics(probs, labels, CLASS_NAMES)
    print_summary(metrics, CLASS_NAMES)

    # ── Error analysis ────────────────────────────────────────
    errors = worst_case_errors(probs, labels, paths, CLASS_NAMES, top_n=20)
    print_error_analysis(errors)

    # ── Save JSON ─────────────────────────────────────────────
    print("  Saving results...")
    save_results(metrics, errors, meta, out_dir)

    # ── Plots ─────────────────────────────────────────────────
    if not args.no_plots:
        print("\n  Generating plots...")
        plot_confusion_matrices(
            metrics["confusion_matrix"], metrics["confusion_matrix_norm"],
            CLASS_NAMES, out_dir,
        )
        plot_roc_curves(probs, labels, CLASS_NAMES, out_dir)
        plot_precision_recall_curves(probs, labels, CLASS_NAMES, out_dir)
        plot_per_class_f1(metrics, CLASS_NAMES, out_dir)
        plot_calibration(probs, labels, out_dir)
        plot_confidence_distribution_per_class(probs, labels, CLASS_NAMES, out_dir)

    print(f"\n  All outputs written to: {out_dir.resolve()}/")
    print("  ├── eval_report.json")
    print("  ├── worst_errors.json")
    if not args.no_plots:
        print("  ├── confusion_matrix.png")
        print("  ├── roc_curves.png")
        print("  ├── pr_curves.png")
        print("  ├── per_class_f1.png")
        print("  ├── calibration.png")
        print("  └── confidence_violin.png")
    print()


if __name__ == "__main__":
    main()
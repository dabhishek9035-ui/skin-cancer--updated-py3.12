"""
Train an app-compatible melanoma-vs-nevus model.

This script trains only on HAM10000 `mel` and `nv` images, while keeping the
same 7-output EfficientNet-B0 production head that app.py expects. The five
unused class logits are still present so the checkpoint loads in app.py, but
the loss only sees mel/nv targets and learns to suppress the unused classes.

Example:
    python train_new.py --epochs 20 --batch-size 32
    python app.py --ckpt outputs/checkpoints/mel_nv_best.pth
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "skin-cancer-mnist-ham10000"
DEFAULT_OUT_DIR = BASE_DIR / "outputs" / "checkpoints"

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
TRAIN_CLASSES = ["mel", "nv"]
TARGET_INDEX = {name: CLASS_NAMES.index(name) for name in TRAIN_CLASSES}
BINARY_TO_FULL = [TARGET_INDEX["nv"], TARGET_INDEX["mel"]]
BINARY_LABEL_FROM_FULL = {
    TARGET_INDEX["nv"]: 0,
    TARGET_INDEX["mel"]: 1,
}


class ProductionHeadClassifier(nn.Module):
    """Matches app.py _ProductionHeadClassifier exactly."""

    def __init__(self, num_classes: int = 7, dropout: float = 0.3) -> None:
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_features = backbone.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.15),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class MelNvDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[Path, int, str]],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label, _group = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def find_image_root(data_dir: Path) -> Path:
    dataset_root = data_dir / "dataset"
    if dataset_root.exists():
        return dataset_root
    return data_dir


def read_metadata_samples(data_dir: Path) -> List[Tuple[Path, int, str]]:
    image_root = find_image_root(data_dir)
    metadata_path = data_dir / "HAM10000_metadata.csv"
    samples: List[Tuple[Path, int, str]] = []

    if metadata_path.exists():
        with metadata_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dx = row.get("dx", "").strip()
                if dx not in TRAIN_CLASSES:
                    continue
                image_id = row.get("image_id", "").strip()
                lesion_id = row.get("lesion_id", image_id).strip() or image_id
                path = image_root / dx / f"{image_id}.jpg"
                if path.exists():
                    samples.append((path, TARGET_INDEX[dx], lesion_id))

    if samples:
        return samples

    for cls in TRAIN_CLASSES:
        for path in sorted((image_root / cls).glob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                samples.append((path, TARGET_INDEX[cls], path.stem))

    return samples


def summarize_counts(samples: Sequence[Tuple[Path, int, str]]) -> Dict[str, int]:
    counts = Counter(label for _path, label, _group in samples)
    return {CLASS_NAMES[label]: counts[label] for label in sorted(counts)}


def make_split(
    samples: Sequence[Tuple[Path, int, str]],
    val_size: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    labels = np.array([label for _path, label, _group in samples])
    groups = np.array([group for _path, _label, group in samples])
    indices = np.arange(len(samples))

    # Prefer lesion-level splitting to reduce duplicate-lesion leakage.
    group_to_labels: Dict[str, set[int]] = defaultdict(set)
    for group, label in zip(groups, labels):
        group_to_labels[str(group)].add(int(label))

    if len(group_to_labels) > 2 and all(len(v) == 1 for v in group_to_labels.values()):
        unique_groups = np.array(list(group_to_labels.keys()))
        group_labels = np.array([next(iter(group_to_labels[g])) for g in unique_groups])
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        train_group_idx, val_group_idx = next(splitter.split(unique_groups, group_labels))
        train_groups = set(unique_groups[train_group_idx])
        val_groups = set(unique_groups[val_group_idx])
        train_idx = [int(i) for i in indices if groups[i] in train_groups]
        val_idx = [int(i) for i in indices if groups[i] in val_groups]
        return train_idx, val_idx

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(indices, labels, groups))
    return [int(i) for i in train_idx], [int(i) for i in val_idx]


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_tfms = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.72, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.12, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return train_tfms, val_tfms


def make_sampler(dataset: Dataset, indices: Sequence[int]) -> WeightedRandomSampler:
    labels = [dataset.samples[i][1] for i in indices]  # type: ignore[attr-defined]
    counts = Counter(labels)
    weights = []
    for label in labels:
        base = 1.0 / math.sqrt(counts[label])
        if label == TARGET_INDEX["mel"]:
            base *= 1.35
        weights.append(base)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


class BinaryFocalCrossEntropy(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
        )
        pt = torch.exp(-ce)
        focal = (1.0 - pt).pow(self.gamma)
        return (focal * ce).mean()


def make_loss(train_labels: Sequence[int], device: torch.device) -> nn.Module:
    counts = Counter(train_labels)
    nv_count = max(1, counts[TARGET_INDEX["nv"]])
    mel_count = max(1, counts[TARGET_INDEX["mel"]])
    mel_boost = math.sqrt(nv_count / mel_count)
    weights = torch.tensor([1.0, mel_boost], dtype=torch.float32, device=device)
    weights = weights / weights.mean()
    return BinaryFocalCrossEntropy(class_weights=weights, gamma=1.5)


def load_initial_weights(model: nn.Module, ckpt_path: Path, device: torch.device) -> None:
    if not ckpt_path.exists():
        print(f"[init] No checkpoint found at {ckpt_path}. Training from random weights.")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model_state = model.state_dict()
    compatible = {
        k: v
        for k, v in state.items()
        if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)
    }
    model_state.update(compatible)
    model.load_state_dict(model_state)
    print(f"[init] Loaded {len(compatible)}/{len(model_state)} compatible tensors from {ckpt_path}")


def suppress_unused_output_bias(model: ProductionHeadClassifier, bias_value: float = -4.0) -> None:
    final = model.classifier[-1]
    if not isinstance(final, nn.Linear):
        return
    with torch.no_grad():
        for idx, _name in enumerate(CLASS_NAMES):
            if idx not in TARGET_INDEX.values():
                final.bias[idx] = bias_value


def set_backbone_trainable(model: ProductionHeadClassifier, trainable: bool) -> None:
    for param in model.features.parameters():
        param.requires_grad = trainable
    for param in model.avgpool.parameters():
        param.requires_grad = trainable
    for param in model.classifier.parameters():
        param.requires_grad = True


def build_optimizer(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float):
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("features") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features") and p.requires_grad]
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def filter_mel_nv(logits: torch.Tensor) -> torch.Tensor:
    fill_value = torch.finfo(logits.dtype).min if logits.is_floating_point() else -1_000_000
    mask = torch.full_like(logits, fill_value)
    for cls in TRAIN_CLASSES:
        idx = TARGET_INDEX[cls]
        mask[:, idx] = logits[:, idx]
    return mask


def extract_binary_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, BINARY_TO_FULL]


def remap_labels_to_binary(labels: torch.Tensor) -> torch.Tensor:
    binary = labels.clone()
    binary[labels == TARGET_INDEX["nv"]] = 0
    binary[labels == TARGET_INDEX["mel"]] = 1
    return binary.long()


def compute_binary_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(extract_binary_logits(logits), dim=1)[:, 1]


def threshold_predictions(mel_probs: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(mel_probs >= threshold, TARGET_INDEX["mel"], TARGET_INDEX["nv"])


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    amp: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_labels: List[int] = []
    all_mel_probs: List[float] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        binary_labels = remap_labels_to_binary(labels)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(images)
                binary_logits = extract_binary_logits(logits)
                loss = criterion(binary_logits, binary_labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        all_labels.extend(labels.cpu().tolist())
        all_mel_probs.extend(compute_binary_probabilities(logits.detach()).cpu().tolist())

    y_true = np.array(all_labels)
    mel_probs = np.array(all_mel_probs, dtype=np.float32)
    return total_loss / max(1, len(loader.dataset)), y_true, mel_probs


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mel_probs: np.ndarray | None = None) -> Dict[str, float]:
    labels = [TARGET_INDEX["mel"], TARGET_INDEX["nv"]]
    mel_recall = float(
        ((y_pred == TARGET_INDEX["mel"]) & (y_true == TARGET_INDEX["mel"])).sum()
        / max(1, (y_true == TARGET_INDEX["mel"]).sum())
    )
    mel_precision = float(
        ((y_pred == TARGET_INDEX["mel"]) & (y_true == TARGET_INDEX["mel"])).sum()
        / max(1, (y_pred == TARGET_INDEX["mel"]).sum())
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "mel_f1": float(f1_score(y_true, y_pred, labels=[TARGET_INDEX["mel"]], average="macro")),
        "nv_f1": float(f1_score(y_true, y_pred, labels=[TARGET_INDEX["nv"]], average="macro")),
        "mel_recall": mel_recall,
        "mel_precision": mel_precision,
    }
    if mel_probs is not None:
        metrics["mel_prob_mean"] = float(np.mean(mel_probs))
    return metrics


def tune_threshold(
    y_true: np.ndarray,
    mel_probs: np.ndarray,
    min_mel_recall: float,
) -> Tuple[float, Dict[str, float], np.ndarray]:
    best_threshold = 0.5
    best_score = -1.0
    best_metrics: Dict[str, float] | None = None
    best_pred: np.ndarray | None = None

    for threshold in np.linspace(0.20, 0.80, 61):
        preds = threshold_predictions(mel_probs, float(threshold))
        metrics = compute_metrics(y_true, preds, mel_probs)
        score = (
            0.55 * metrics["mel_f1"]
            + 0.25 * metrics["macro_f1"]
            + 0.20 * metrics["balanced_accuracy"]
        )
        if metrics["mel_recall"] < min_mel_recall:
            score -= 0.25

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
            best_pred = preds

    assert best_metrics is not None and best_pred is not None
    best_metrics["decision_threshold"] = best_threshold
    return best_threshold, best_metrics, best_pred


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    metrics: Dict[str, float],
    args: argparse.Namespace,
    counts: Dict[str, int],
    decision_threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "class_names": CLASS_NAMES,
            "trained_classes": TRAIN_CLASSES,
            "dataset_counts": counts,
            "img_size": IMG_SIZE,
            "mean": MEAN,
            "std": STD,
            "decision_threshold": decision_threshold,
            "args": vars(args),
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train mel/nv-only model compatible with app.py")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--init-ckpt", type=Path, default=BASE_DIR / "efficientnet_ham10000_best.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-sampler", action="store_true", help="Disable imbalance-aware weighted sampler")
    parser.add_argument("--min-mel-recall", type=float, default=0.72)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"[device] {device}")

    samples = read_metadata_samples(args.data_dir)
    if not samples:
        raise FileNotFoundError(f"No mel/nv images found under {args.data_dir}")

    total_counts = summarize_counts(samples)
    print(f"[data] total samples: {len(samples)}")
    print(f"[data] class counts: {total_counts}")
    ratio = total_counts.get("nv", 0) / max(1, total_counts.get("mel", 0))
    print(f"[data] imbalance nv/mel: {ratio:.2f}x")

    train_idx, val_idx = make_split(samples, args.val_size, args.seed)
    train_counts = summarize_counts([samples[i] for i in train_idx])
    val_counts = summarize_counts([samples[i] for i in val_idx])
    print(f"[split] train={len(train_idx)} {train_counts}")
    print(f"[split] val={len(val_idx)} {val_counts}")

    train_tfms, val_tfms = build_transforms()
    train_ds_full = MelNvDataset(samples, transform=train_tfms)
    val_ds_full = MelNvDataset(samples, transform=val_tfms)
    train_ds = Subset(train_ds_full, train_idx)
    val_ds = Subset(val_ds_full, val_idx)

    sampler = None if args.no_sampler else make_sampler(train_ds_full, train_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = ProductionHeadClassifier(num_classes=len(CLASS_NAMES)).to(device)
    load_initial_weights(model, args.init_ckpt, device)
    suppress_unused_output_bias(model)

    train_labels = [samples[i][1] for i in train_idx]
    criterion = make_loss(train_labels, device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -1.0
    best_epoch = 0
    best_threshold = 0.5
    best_path = args.out_dir / "mel_nv_best.pth"
    final_path = args.out_dir / "mel_nv_final.pth"
    save_metrics: Dict[str, float] = {}
    final_threshold = 0.5
    final_true: np.ndarray | None = None
    final_pred: np.ndarray | None = None

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        frozen = epoch <= args.freeze_epochs
        set_backbone_trainable(model, trainable=not frozen)
        optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)

        train_loss, train_true, train_probs = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler
        )
        train_pred = threshold_predictions(train_probs, 0.5)
        train_metrics = compute_metrics(train_true, train_pred, train_probs)

        val_loss, val_true, val_probs = run_epoch(
            model, val_loader, criterion, device, optimizer=None, scaler=None
        )
        val_threshold, val_metrics, val_pred = tune_threshold(
            val_true, val_probs, min_mel_recall=args.min_mel_recall
        )
        final_threshold = val_threshold
        final_true = val_true
        final_pred = val_pred

        elapsed = time.time() - started
        print(
            f"[epoch {epoch:03d}] "
            f"mode={'head' if frozen else 'full'} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"mel_f1={val_metrics['mel_f1']:.4f} nv_f1={val_metrics['nv_f1']:.4f} "
            f"mel_recall={val_metrics['mel_recall']:.4f} thr={val_threshold:.2f} "
            f"time={elapsed:.1f}s"
        )

        save_metrics = {
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "train_loss": train_loss,
            "val_loss": val_loss,
        }

        selection_score = 0.6 * val_metrics["mel_f1"] + 0.4 * val_metrics["macro_f1"]
        if val_metrics["mel_recall"] < args.min_mel_recall:
            selection_score -= 0.20

        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            best_threshold = val_threshold
            save_checkpoint(best_path, model, epoch, save_metrics, args, total_counts, best_threshold)
            print(
                f"[save] new best score {best_score:.4f} "
                f"(mel_f1={val_metrics['mel_f1']:.4f}, thr={best_threshold:.2f}) -> {best_path}"
            )

        if epoch - best_epoch >= args.patience:
            print(f"[early-stop] no macro F1 improvement for {args.patience} epochs")
            break

    save_checkpoint(final_path, model, epoch, save_metrics, args, total_counts, final_threshold)

    labels = [TARGET_INDEX["mel"], TARGET_INDEX["nv"]]
    print("\n[classification report on last validation epoch]")
    assert final_true is not None and final_pred is not None
    print(classification_report(final_true, final_pred, labels=labels, target_names=TRAIN_CLASSES, digits=4))
    print("[confusion matrix rows=true cols=pred, order=mel,nv]")
    print(confusion_matrix(final_true, final_pred, labels=labels))

    report_path = args.out_dir / "mel_nv_training_summary.json"
    report_path.write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_selection_score": best_score,
                "best_threshold": best_threshold,
                "best_checkpoint": str(best_path),
                "final_checkpoint": str(final_path),
                "dataset_counts": total_counts,
                "train_counts": train_counts,
                "val_counts": val_counts,
                "last_metrics": save_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[done] best checkpoint: {best_path}")
    print(f"[done] final checkpoint: {final_path}")
    print(f"[done] summary: {report_path}")
    print("[app] run: python app.py --ckpt outputs/checkpoints/mel_nv_best.pth")


if __name__ == "__main__":
    main()

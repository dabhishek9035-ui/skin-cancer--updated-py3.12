"""
DermaScan AI — Flask Backend (combined single-model + cascade)
==============================================================
Serves index.html and powers all API endpoints consumed by the frontend.

Endpoints:
  GET  /                    → index.html
  POST /predict             → run model inference, store in history, return JSON
  GET  /history             → list all scans from SQLite
  DELETE /history/<id>      → delete one scan, return updated list
  POST /history/clear       → delete all scans
  GET  /history/export      → download history as JSON file
  GET  /history/<id>        → get single scan JSON
  POST /report/download     → generate + download HTML report for current result
  GET  /report/download/<id>→ download HTML report for a history scan
  GET  /disease_info        → return disease guide JSON

Usage (single-model mode):
  python app_combined.py
  python app_combined.py --ckpt efficientnet_ham10000_best.pth
  python app_combined.py --ckpt model.pth --port 8080
  python app_combined.py --ckpt model.pth --temperature 1.8

Usage (cascade mode):
  python app_combined.py --cascade
  python app_combined.py --cascade --primary-ckpt efficientnet_ham10000_final.pth --verify-ckpt mel_nv_final.pth
  python app_combined.py --cascade --primary-temperature 2.0 --verify-temperature 2.0

Cascade flow:
  1. Run the uploaded image through the primary (7-class) model.
  2. If prediction is NOT melanoma → return primary result.
  3. If prediction IS melanoma → run the mel/nv verifier and return that result.

Temperature Scaling (post-hoc calibration):
  Divides raw logits by T before softmax.  T > 1 softens the distribution
  (reduces overconfidence); T < 1 sharpens it.  Tune T on a held-out
  validation set via NLL minimisation — a typical starting point for
  EfficientNet-B0 / HAM10000 is T ≈ 1.5–2.5.
  ROC-AUC and macro-F1 are invariant to T (argmax is unchanged); only the
  probability magnitudes change.

Requirements:
  pip install flask torch torchvision pillow
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sqlite3
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image
from torchvision import models, transforms

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
DB_PATH    = BASE_DIR / "dermascan.db"
IMG_SIZE   = 224
MEAN       = [0.485, 0.456, 0.406]
STD        = [0.229, 0.224, 0.225]
MAX_IMG_MB = 10          # reject uploads > 10 MB
THUMB_SIZE = (300, 300)  # stored thumbnail size

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL_INDEX   = CLASS_NAMES.index("mel")

CLASS_MAP = {
    "akiec": "actinic_keratoses",
    "bcc":   "basal_cell_carcinoma",
    "bkl":   "benign_keratosis",
    "df":    "dermatofibroma",
    "mel":   "melanoma",
    "nv":    "nevus",
    "vasc":  "vascular",
}

CLASS_DISPLAY = {
    "akiec": "Actinic Keratoses",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesion",
}

CLASS_INFO = {
    "akiec": {
        "full_name":   "Actinic Keratoses / Intraepithelial Carcinoma",
        "risk":        "Pre-malignant",
        "is_cancerous": False,
        "malignancy_label": "Pre-cancerous",
        "risk_level":  "Medium",
        "description": (
            "Rough, scaly patches caused by years of UV exposure. "
            "Without treatment, roughly 5–10% may progress to squamous cell carcinoma. "
            "Common on the scalp, face, ears, lips, and backs of hands."
        ),
        "precautions": [
            "Avoid prolonged sun exposure, especially between 10 am – 4 pm.",
            "Apply broad-spectrum SPF 50+ sunscreen daily.",
            "Wear protective clothing and wide-brimmed hats outdoors.",
            "Do not pick or scratch affected areas to avoid infection.",
        ],
        "recommended_actions": [
            "Book an appointment with a dermatologist within 4–6 weeks.",
            "Discuss cryotherapy, topical 5-FU, or photodynamic therapy with your doctor.",
            "Perform monthly self-skin checks and photograph lesions for comparison.",
            "Avoid tanning beds and artificial UV sources entirely.",
        ],
        "next_steps": [
            "Schedule a dermatology consultation",
            "Apply SPF 50+ sunscreen every morning",
            "Photograph the lesion monthly for comparison",
            "Ask your GP for a referral if needed",
        ],
        "action": "Consult a dermatologist promptly.",
    },
    "bcc": {
        "full_name":   "Basal Cell Carcinoma",
        "risk":        "Malignant",
        "is_cancerous": True,
        "malignancy_label": "Cancerous",
        "risk_level":  "High",
        "description": (
            "The most common form of skin cancer. Arises from basal cells in the deepest "
            "layer of the epidermis. Rarely metastasises but causes significant local tissue "
            "destruction if untreated. Strongly associated with cumulative UV exposure."
        ),
        "precautions": [
            "Do not delay seeking medical attention — early treatment is highly effective.",
            "Protect the area from sun exposure; cover with clothing or bandage.",
            "Avoid any home remedies or attempts to remove the lesion yourself.",
            "Use SPF 50+ sunscreen on all exposed skin daily.",
        ],
        "recommended_actions": [
            "See a dermatologist or surgeon urgently (within 1–2 weeks).",
            "Surgical excision, Mohs surgery, or radiation will be discussed by your doctor.",
            "Inform your GP so a referral pathway can be established.",
            "After treatment, schedule 6-monthly skin cancer surveillance checks.",
        ],
        "next_steps": [
            "See a dermatologist urgently (within 2 weeks)",
            "Do not expose lesion to UV light",
            "Arrange GP referral for treatment pathway",
            "Schedule regular post-treatment surveillance",
        ],
        "action": "Seek dermatological care as soon as possible.",
    },
    "bkl": {
        "full_name":   "Benign Keratosis-like Lesions",
        "risk":        "Benign",
        "is_cancerous": False,
        "malignancy_label": "Benign",
        "risk_level":  "Low",
        "description": (
            "Encompasses seborrheic keratoses, solar lentigines, and lichen-planus like "
            "keratoses. Generally harmless and very common in adults over 50. "
            "Can closely mimic melanoma, so professional confirmation is valuable."
        ),
        "precautions": [
            "Monitor for rapid changes in size, colour, or shape (ABCDE rule).",
            "Avoid excessive sun exposure to prevent further lesions.",
            "Do not scratch or try to remove lesions yourself.",
        ],
        "recommended_actions": [
            "Schedule a routine dermatology review to confirm the diagnosis.",
            "If cosmetically bothersome, discuss removal options with a dermatologist.",
            "Perform annual skin checks as part of routine preventive care.",
        ],
        "next_steps": [
            "Book a routine dermatology review",
            "Monitor with monthly self-checks",
            "Use SPF 30+ daily",
        ],
        "action": "Routine dermatology follow-up is recommended.",
    },
    "df": {
        "full_name":   "Dermatofibroma",
        "risk":        "Benign",
        "is_cancerous": False,
        "malignancy_label": "Benign",
        "risk_level":  "Low",
        "description": (
            "A common benign fibrous nodule, most often found on the lower legs. "
            "Firm to the touch, typically painless but may itch. "
            "Very rarely undergoes malignant transformation. Often follows a minor injury."
        ),
        "precautions": [
            "No urgent action required.",
            "Avoid trauma to the lesion.",
            "Monitor for any rapid change in appearance.",
        ],
        "recommended_actions": [
            "Consult a dermatologist if the lesion changes or becomes painful.",
            "Removal (excision) is possible if cosmetically bothersome.",
            "Continue routine annual skin checks.",
        ],
        "next_steps": [
            "No immediate action needed",
            "Monitor for any changes",
            "Annual skin check recommended",
        ],
        "action": "No immediate action required; monitor for changes.",
    },
    "mel": {
        "full_name":   "Melanoma",
        "risk":        "Malignant — High Priority",
        "is_cancerous": True,
        "malignancy_label": "Malignant",
        "risk_level":  "High",
        "description": (
            "The most dangerous form of skin cancer, arising from melanocytes. "
            "Can metastasise rapidly to lymph nodes and organs. "
            "Key warning signs follow the ABCDE rule: Asymmetry, Border irregularity, "
            "Colour variation, Diameter > 6 mm, Evolution over time."
        ),
        "precautions": [
            "⚠️ Do not delay — melanoma survival is strongly stage-dependent.",
            "Do not expose the lesion to UV light or sunbeds.",
            "Avoid any attempt to biopsy or remove the lesion yourself.",
            "Inform close family members — first-degree relatives have elevated risk.",
        ],
        "recommended_actions": [
            "Seek urgent dermatology or oncology referral immediately.",
            "A dermoscopy-guided biopsy is the standard first diagnostic step.",
            "Discuss staging (sentinel lymph node biopsy) with your specialist.",
            "Explore immunotherapy and targeted therapy options if metastatic.",
        ],
        "next_steps": [
            "⚠️ Seek urgent specialist evaluation TODAY",
            "Do NOT expose lesion to sunlight",
            "Bring a trusted person to your consultation",
            "Ask about sentinel lymph node biopsy",
            "Inform immediate family members of elevated risk",
        ],
        "action": "⚠️ Seek urgent specialist evaluation immediately.",
    },
    "nv": {
        "full_name":   "Melanocytic Nevi (Common Mole)",
        "risk":        "Benign",
        "is_cancerous": False,
        "malignancy_label": "Benign",
        "risk_level":  "Low",
        "description": (
            "Common moles — benign proliferations of melanocytes present in nearly all adults. "
            "Most are entirely harmless. Monitor using the ABCDE rule for signs of malignant "
            "transformation into melanoma."
        ),
        "precautions": [
            "Apply broad-spectrum sunscreen SPF 30+ daily.",
            "Avoid tanning beds.",
            "Perform monthly self-examinations using good lighting and a mirror.",
        ],
        "recommended_actions": [
            "Annual dermatology skin check is recommended.",
            "Use a mole-tracking app or photograph moles regularly for comparison.",
            "See a dermatologist promptly if any mole changes rapidly.",
        ],
        "next_steps": [
            "Continue annual skin checks",
            "Photograph moles for future comparison",
            "Use SPF 30+ daily",
        ],
        "action": "Annual skin checks recommended.",
    },
    "vasc": {
        "full_name":   "Vascular Lesions",
        "risk":        "Benign",
        "is_cancerous": False,
        "malignancy_label": "Benign",
        "risk_level":  "Low",
        "description": (
            "Includes angiomas, angiokeratomas, haemorrhage, and pyogenic granulomas. "
            "Arise from blood vessel proliferation. Generally benign, but pyogenic "
            "granulomas can bleed significantly. Rarely indicate systemic disease."
        ),
        "precautions": [
            "Avoid trauma to the lesion to prevent bleeding.",
            "If bleeding occurs and does not stop within 10 minutes, seek medical attention.",
        ],
        "recommended_actions": [
            "Dermatology review is advisable to confirm the type of vascular lesion.",
            "Laser therapy or surgical removal are options if symptomatic.",
            "No urgent action required for asymptomatic lesions.",
        ],
        "next_steps": [
            "Book a routine dermatology review",
            "Avoid trauma to the lesion",
            "Seek care if lesion bleeds repeatedly",
        ],
        "action": "Dermatology review is advisable.",
    },
}

DISEASE_GUIDE = {
    "actinic_keratoses": {
        "severity": "medium",
        "urgency":  "moderate",
        "description": (
            "Sun-induced pre-cancerous patches on sun-exposed skin. "
            "Rough, dry, scaly texture. 5–10% risk of progressing to squamous cell carcinoma "
            "if left untreated. Very common in adults over 40 with high UV exposure history."
        ),
        "symptoms":     ["Rough scaly patch", "Itching or burning", "Hard wart-like surface",
                         "Flat to slightly raised lesion", "Colour variation (pink/red/brown)"],
        "risk_factors": ["Cumulative UV exposure", "Fair skin/light hair",
                         "Age over 40", "History of sunburns", "Immunosuppression"],
        "recommended_action": "Consult a dermatologist within 4–6 weeks for evaluation.",
    },
    "basal_cell_carcinoma": {
        "severity": "high",
        "urgency":  "immediate",
        "description": (
            "The most common skin cancer worldwide. Slow-growing but locally destructive "
            "if untreated. Rarely metastasises. Appears as a pearly bump, flat scar-like "
            "lesion, or bleeding/scabbing sore that does not heal."
        ),
        "symptoms":     ["Pearly or waxy bump", "Flat flesh-coloured lesion",
                         "Bleeding or scabbing sore", "Pinkish growth with raised edges",
                         "Does not heal after weeks"],
        "risk_factors": ["Chronic UV exposure", "Radiation therapy history",
                         "Fair skin", "Personal or family history of skin cancer",
                         "Arsenic exposure"],
        "recommended_action": "Seek a dermatologist urgently (within 1–2 weeks).",
    },
    "benign_keratosis": {
        "severity": "low",
        "urgency":  "low",
        "description": (
            "A broad group of benign skin growths including seborrheic keratoses and "
            "solar lentigines. Extremely common in adults over 50. Waxy, 'stuck-on' "
            "appearance. No malignant potential but can mimic more serious lesions."
        ),
        "symptoms":     ["Waxy or wart-like surface", "Tan/brown/black coloration",
                         "Stuck-on appearance", "Round or oval shape",
                         "Slight itching occasionally"],
        "risk_factors": ["Age over 50", "Sun exposure",
                         "Family history", "Genetic predisposition"],
        "recommended_action": "Routine dermatology review. No urgent action needed.",
    },
    "dermatofibroma": {
        "severity": "low",
        "urgency":  "low",
        "description": (
            "A common benign fibrous nodule, usually on the legs. "
            "Feels firm and may dimple inward when pinched (Fitzpatrick sign). "
            "Often appears after a minor insect bite or skin trauma. Very stable over time."
        ),
        "symptoms":     ["Firm raised nodule", "Brown/tan/pink colour",
                         "Dimples when pinched", "Mild itching",
                         "Usually < 1 cm in diameter"],
        "risk_factors": ["Minor skin injury", "Insect bites",
                         "Female sex (more common)", "Age 20–50"],
        "recommended_action": "No urgent action. See a dermatologist if it changes.",
    },
    "melanoma": {
        "severity": "high",
        "urgency":  "immediate",
        "description": (
            "The deadliest form of skin cancer. Arises from melanocytes and can spread "
            "rapidly. 5-year survival exceeds 98% when detected at stage I, dropping to "
            "~25% at stage IV. Early detection is critical. Apply the ABCDE rule regularly."
        ),
        "symptoms":     ["Asymmetric lesion", "Irregular/jagged border",
                         "Multiple colours in one lesion", "Diameter > 6 mm",
                         "Changing over weeks or months", "Bleeding or itching mole"],
        "risk_factors": ["Excessive UV exposure", "History of sunburns",
                         "Family history of melanoma", "Many moles (> 50)",
                         "Fair skin/blue eyes", "Weakened immune system"],
        "recommended_action": "⚠️ Seek URGENT dermatology evaluation immediately.",
    },
    "nevus": {
        "severity": "low",
        "urgency":  "low",
        "description": (
            "Common moles — clusters of pigmented cells. Present in virtually all adults. "
            "Most are entirely harmless and stable throughout life. Regular monitoring "
            "with the ABCDE rule helps detect rare malignant change early."
        ),
        "symptoms":     ["Round or oval shape", "Uniform brown/tan colour",
                         "Smooth border", "Flat or slightly raised",
                         "Consistent appearance over years"],
        "risk_factors": ["Sun exposure in childhood", "Fair skin",
                         "Family history", "Having > 50 moles increases melanoma risk"],
        "recommended_action": "Annual skin check. Monitor with ABCDE rule monthly.",
    },
    "vascular": {
        "severity": "low",
        "urgency":  "low",
        "description": (
            "A group of lesions arising from abnormal blood vessels, including cherry "
            "angiomas, angiokeratomas, and pyogenic granulomas. Generally benign and very "
            "common. Pyogenic granulomas can bleed profusely despite their small size."
        ),
        "symptoms":     ["Bright red/purple coloration", "Smooth domed surface",
                         "Bleeds easily when traumatised", "Appears suddenly",
                         "Ranges from pinpoint to several centimetres"],
        "risk_factors": ["Age (angiomas increase with age)", "Pregnancy",
                         "Skin trauma or injury", "Certain medications"],
        "recommended_action": "Routine dermatology review. Seek care if bleeding occurs.",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL  (auto-detects head architecture)
# ─────────────────────────────────────────────────────────────────────────────

class _OriginalHeadClassifier(nn.Module):
    """Matches train_ham10000.py / train_ham10000_v2.py (bare state_dict save)."""
    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        bb = models.efficientnet_b0(weights=None)
        self.features   = bb.features
        self.avgpool    = bb.avgpool
        in_f            = bb.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_f, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


class _ProductionHeadClassifier(nn.Module):
    """Matches train_ham10000_production.py (CheckpointManager save)."""
    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        bb = models.efficientnet_b0(weights=None)
        self.features   = bb.features
        self.avgpool    = bb.avgpool
        in_f            = bb.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_f),
            nn.Dropout(p=0.3),
            nn.Linear(in_f, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.15),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


# ─────────────────────────────────────────────────────────────────────────────
# 2b. TEMPERATURE SCALING  (post-hoc calibration)
# ─────────────────────────────────────────────────────────────────────────────

class TemperatureScaler(nn.Module):
    """
    Wraps any classifier and applies post-hoc temperature scaling.

    Temperature scaling is a single-parameter calibration method (Guo et al.,
    2017 — "On Calibration of Modern Neural Networks").  It divides the raw
    logits by a learned (or manually chosen) scalar T before softmax:

        p_calibrated = softmax(logits / T)

    Properties
    ----------
    * T > 1  →  softens the distribution, reducing overconfidence.
    * T < 1  →  sharpens the distribution (rarely needed).
    * T = 1  →  identity; equivalent to the original model.
    * argmax is invariant to T, so accuracy / ROC-AUC / macro-F1
      are completely unaffected.

    Tuning T
    --------
    The optimal T minimises NLL on a held-out calibration set.
    For EfficientNet-B0 / HAM10000 a good starting range is T ∈ [1.5, 2.5].
    Use `calibrate_temperature()` below if you have a validation DataLoader.
    """

    def __init__(self, model: nn.Module, temperature: float = 1.5) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "temperature",
            torch.tensor(max(temperature, 1e-3), dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x) / self.temperature

    def set_temperature(self, T: float) -> None:
        if T <= 0:
            raise ValueError(f"Temperature must be positive, got {T}")
        self.temperature.fill_(T)

    @property
    def T(self) -> float:
        return float(self.temperature.item())


def calibrate_temperature(
    model: nn.Module,
    val_loader,
    device: torch.device,
    lr: float = 0.01,
    max_iter: int = 50,
) -> float:
    """
    Fit temperature T on a validation DataLoader by minimising NLL.

    Uses L-BFGS (same as Guo et al. 2017) over collected logits so the
    base model weights are never touched.

    Returns
    -------
    Optimal T as a float.  Apply it via scaler.set_temperature(T).
    """
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    logits_cat = torch.cat(all_logits)
    labels_cat = torch.cat(all_labels)

    T = nn.Parameter(torch.ones(1) * 1.5)
    optimiser = torch.optim.LBFGS([T], lr=lr, max_iter=max_iter)
    criterion = nn.CrossEntropyLoss()

    def _closure():
        optimiser.zero_grad()
        scaled = logits_cat / T.clamp(min=1e-3)
        loss   = criterion(scaled, labels_cat)
        loss.backward()
        return loss

    optimiser.step(_closure)

    T_opt = float(T.clamp(min=1e-3).item())
    print(f"[calibrate_temperature] Optimal T = {T_opt:.4f}")
    return T_opt


def load_model(ckpt_path: str, device: torch.device,
               temperature: float = 2.0) -> TemperatureScaler:
    """
    Load checkpoint, auto-detect head architecture, wrap with TemperatureScaler.

    Returns
    -------
    TemperatureScaler wrapping the base EfficientNet-B0 model, in eval() mode.
    """
    print(f"Loading checkpoint : {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt

    head  = "production" if "classifier.0.weight" in state else "original"
    base  = (_ProductionHeadClassifier if head == "production"
             else _OriginalHeadClassifier)(num_classes=len(CLASS_NAMES))
    base.load_state_dict(state)

    print(f"  Head        : {head}")
    print(f"  Device      : {device}")
    if isinstance(ckpt, dict) and "metrics" in ckpt:
        m = ckpt["metrics"]
        print(f"  Metrics     : macro_f1={m.get('macro_f1','?')}  "
              f"epoch={ckpt.get('epoch','?')}")

    scaler = TemperatureScaler(base, temperature=temperature)
    scaler.to(device).eval()
    print(f"  Calibration : Temperature Scaling  T = {scaler.T:.4f}")
    print(f"  (Tip: tune T on your val set with calibrate_temperature())")
    return scaler


# ─────────────────────────────────────────────────────────────────────────────
# 2c. CASCADE MODEL  (melanoma verifier wrapper)
# ─────────────────────────────────────────────────────────────────────────────

class CascadeMelanomaVerifier(nn.Module):
    """
    Two-stage cascade model.

    Inference flow:
      1. Run the primary (7-class) model.
      2. If primary does NOT predict melanoma → return primary logits.
      3. If primary predicts melanoma → run the verifier and return its logits.

    Both primary and verifier are TemperatureScaler instances so calibration
    is applied independently to each stage.
    """

    def __init__(self, primary: nn.Module, verifier: nn.Module) -> None:
        super().__init__()
        self.primary  = primary
        self.verifier = verifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary_logits = self.primary(x)
        primary_pred   = primary_logits.argmax(dim=1)
        needs_verify   = primary_pred == MEL_INDEX

        if not bool(needs_verify.any()):
            return primary_logits

        out = primary_logits.clone()
        verifier_logits = self.verifier(x[needs_verify])
        out[needs_verify] = verifier_logits
        return out

    @property
    def T(self) -> str:
        primary_t  = getattr(self.primary,  "T", "?")
        verifier_t = getattr(self.verifier, "T", "?")
        return f"primary={primary_t}, verifier={verifier_t}"


_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@torch.no_grad()
def run_inference(
    image: Image.Image,
    model: nn.Module,
    device: torch.device,
) -> Tuple[str, float, Dict[str, float]]:
    """Run a single image through the model and return (class, confidence, all_probs)."""
    tensor = _TRANSFORM(image.convert("RGB")).unsqueeze(0).to(device)
    calibrated_logits = model(tensor)
    probs = torch.softmax(calibrated_logits, dim=1).squeeze().cpu().numpy()
    idx   = int(probs.argmax())
    cls   = CLASS_NAMES[idx]
    return cls, float(probs[idx]), {c: float(p) for c, p in zip(CLASS_NAMES, probs)}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATABASE
# ─────────────────────────────────────────────────────────────────────────────

def init_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp  TEXT    NOT NULL,
                prediction TEXT    NOT NULL,
                confidence REAL    NOT NULL,
                all_probs  TEXT    NOT NULL,
                classes    TEXT    NOT NULL,
                report     TEXT,
                image_b64  TEXT
            )
        """)
        con.commit()


def _row_to_dict(row: tuple) -> dict:
    return {
        "id":         row[0],
        "timestamp":  row[1],
        "prediction": row[2],
        "confidence": row[3],
        "all_probs":  json.loads(row[4]),
        "classes":    json.loads(row[5]),
        "report":     json.loads(row[6]) if row[6] else None,
        "image":      row[7] or "",
    }


def db_save_scan(db_path: Path, prediction: str, confidence: float,
                 all_probs: dict, classes: list, report: dict,
                 image_b64: str) -> int:
    with sqlite3.connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO scans (timestamp,prediction,confidence,all_probs,classes,report,image_b64)"
            " VALUES (?,?,?,?,?,?,?)",
            (datetime.utcnow().isoformat(), prediction, confidence,
             json.dumps(all_probs), json.dumps(classes),
             json.dumps(report), image_b64),
        )
        con.commit()
        return cur.lastrowid


def db_all_scans(db_path: Path) -> List[dict]:
    with sqlite3.connect(db_path) as con:
        rows = con.execute(
            "SELECT id,timestamp,prediction,confidence,all_probs,classes,report,image_b64"
            " FROM scans ORDER BY id ASC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def db_delete_scan(db_path: Path, scan_id: int) -> List[dict]:
    with sqlite3.connect(db_path) as con:
        con.execute("DELETE FROM scans WHERE id=?", (scan_id,))
        con.commit()
    return db_all_scans(db_path)


def db_clear(db_path: Path) -> None:
    with sqlite3.connect(db_path) as con:
        con.execute("DELETE FROM scans")
        con.commit()


def db_get_scan(db_path: Path, scan_id: int) -> Optional[dict]:
    with sqlite3.connect(db_path) as con:
        row = con.execute(
            "SELECT id,timestamp,prediction,confidence,all_probs,classes,report,image_b64"
            " FROM scans WHERE id=?", (scan_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


# ─────────────────────────────────────────────────────────────────────────────
# 4.  REPORT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_report_data(cls: str, confidence: float, all_probs: dict) -> dict:
    """Build the structured report dict returned by /predict and used to render the UI."""
    info = CLASS_INFO.get(cls, CLASS_INFO["nv"])
    conf_pct = confidence * 100
    if conf_pct >= 85:
        conf_text = f"High confidence ({conf_pct:.1f}%). The model is strongly confident in this prediction."
    elif conf_pct >= 60:
        conf_text = f"Moderate confidence ({conf_pct:.1f}%). Consider re-uploading a clearer, closer image."
    else:
        conf_text = (f"Low confidence ({conf_pct:.1f}%). The model is uncertain — "
                     "please consult a dermatologist regardless of this result.")

    mal_desc_map = {
        "Malignant":     "This lesion type is malignant. Prompt specialist evaluation is essential.",
        "Cancerous":     "This lesion type is malignant. Prompt specialist evaluation is essential.",
        "Pre-cancerous": "This lesion shows pre-malignant changes. Medical evaluation is recommended.",
        "Benign":        "This lesion type is generally benign. Continue routine monitoring.",
    }
    mal_desc = mal_desc_map.get(info["malignancy_label"], "Consult a dermatologist for clarification.")

    risk_desc_map = {
        "High":   "Immediate medical attention is strongly advised.",
        "Medium": "Medical evaluation is recommended within 4–6 weeks.",
        "Low":    "Low risk. Routine annual skin checks are sufficient.",
    }
    risk_desc = risk_desc_map.get(info["risk_level"], "")

    return {
        "confidence_assessment":   conf_text,
        "risk_level":              info["risk_level"],
        "risk_description":        risk_desc,
        "is_cancerous":            info["is_cancerous"],
        "malignancy_label":        info["malignancy_label"],
        "malignancy_description":  mal_desc,
        "condition_summary":       info["description"],
        "precautions":             info["precautions"],
        "recommended_actions":     info["recommended_actions"],
        "next_steps":              info.get("next_steps", info["recommended_actions"]),
    }


def build_html_report(prediction: str, confidence: float, all_probs: dict,
                      classes: list, report: dict, timestamp: str,
                      image_b64: str = "") -> str:
    """Generate a self-contained downloadable HTML report matching the DermaScan theme."""
    info     = CLASS_INFO.get(prediction, CLASS_INFO["nv"])
    conf_pct = confidence * 100
    risk_colors = {"High": "#ef4444", "Medium": "#f97316", "Low": "#22c55e"}
    risk_color  = risk_colors.get(report.get("risk_level", "Low"), "#22c55e")
    sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)

    bars_html = ""
    for cls_key, prob in sorted_probs:
        p_pct = prob * 100
        is_pred = cls_key == prediction
        bar_color = risk_color if is_pred else "rgba(255,255,255,0.12)"
        weight = "700" if is_pred else "400"
        bars_html += f"""
        <div style="margin:8px 0;">
          <div style="display:flex;justify-content:space-between;font-weight:{weight};font-size:13px;margin-bottom:4px;">
            <span>{CLASS_DISPLAY.get(cls_key, cls_key)}</span>
            <span style="color:{bar_color if is_pred else '#9ca3af'}">{p_pct:.1f}%</span>
          </div>
          <div style="background:rgba(255,255,255,0.07);border-radius:6px;height:8px;overflow:hidden;">
            <div style="width:{p_pct:.1f}%;background:{bar_color};height:100%;border-radius:6px;"></div>
          </div>
        </div>"""

    precautions_html = "".join(
        f'<li style="margin:6px 0;color:#9ca3af;font-size:13px;line-height:1.6;">{p}</li>'
        for p in (report.get("precautions") or [])
    )
    actions_html = "".join(
        f'<li style="margin:6px 0;color:#9ca3af;font-size:13px;line-height:1.6;"><strong style="color:#d1d5db">Step {i+1}:</strong> {a}</li>'
        for i, a in enumerate(report.get("recommended_actions") or [])
    )
    img_tag = (
        f'<img src="data:image/jpeg;base64,{image_b64}" '
        f'style="width:160px;height:160px;object-fit:cover;border-radius:12px;border:1px solid rgba(255,255,255,0.1);">'
        if image_b64 else ""
    )
    ts_display = timestamp or datetime.utcnow().isoformat()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DermaScan Report — {CLASS_DISPLAY.get(prediction, prediction)}</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box;margin:0;padding:0;}}
body{{font-family:'DM Sans',sans-serif;background:#040a06;color:#eef5f0;min-height:100vh;padding:40px 24px;}}
.wrap{{max-width:720px;margin:0 auto;}}
.header{{display:flex;align-items:center;justify-content:space-between;margin-bottom:32px;padding-bottom:20px;border-bottom:1px solid rgba(255,255,255,0.08);}}
.brand{{font-family:'Syne',sans-serif;font-size:22px;font-weight:800;background:linear-gradient(90deg,#4ade80,#22d3ee);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}}
.timestamp{{font-size:12px;color:#6b7280;}}
.top-card{{background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:16px;padding:24px;margin-bottom:20px;display:flex;gap:20px;align-items:flex-start;}}
.top-info{{flex:1;}}
.risk-badge{{display:inline-flex;align-items:center;gap:6px;padding:4px 14px;border-radius:100px;font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:14px;background:rgba({",".join(str(int(risk_color.lstrip("#")[i:i+2],16)) for i in (0,2,4))},0.15);color:{risk_color};border:1px solid {risk_color}44;}}
.pred-name{{font-family:'Syne',sans-serif;font-size:26px;font-weight:800;margin-bottom:10px;}}
.conf-label{{font-size:12.5px;color:#9ca3af;margin-bottom:6px;}}
.conf-track{{background:rgba(255,255,255,0.06);border-radius:6px;height:8px;overflow:hidden;}}
.conf-fill{{height:100%;border-radius:6px;background:linear-gradient(90deg,{risk_color},#818cf8);width:{conf_pct:.1f}%;}}
.section{{background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:16px;padding:20px 24px;margin-bottom:16px;}}
.section-title{{font-size:10px;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;color:#3d5c3d;margin-bottom:14px;}}
.desc{{font-size:13.5px;color:#9ca3af;line-height:1.75;font-weight:300;}}
.status-row{{display:flex;align-items:center;gap:10px;margin-bottom:8px;}}
.sdot{{width:9px;height:9px;border-radius:50%;background:{risk_color};box-shadow:0 0 8px {risk_color}99;}}
.slabel{{font-size:14px;font-weight:600;}}
ul{{padding-left:0;list-style:none;}}
.disclaimer{{margin-top:24px;padding:14px 18px;background:rgba(129,140,248,0.07);border:1px solid rgba(129,140,248,0.18);border-radius:12px;font-size:12px;color:#6b7280;line-height:1.7;text-align:center;}}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="brand">DermaScan AI</div>
    <div class="timestamp">Generated: {ts_display[:19].replace("T"," ")} UTC</div>
  </div>

  <div class="top-card">
    {img_tag}
    <div class="top-info">
      <div class="risk-badge">● {report.get("risk_level","?")} Risk · {report.get("malignancy_label","?")}</div>
      <div class="pred-name">{CLASS_DISPLAY.get(prediction, prediction)}</div>
      <div class="conf-label">Model confidence: {conf_pct:.1f}%</div>
      <div class="conf-track"><div class="conf-fill"></div></div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">Condition overview</div>
    <p class="desc">{info["description"]}</p>
  </div>

  <div class="section">
    <div class="section-title">Malignancy status</div>
    <div class="status-row">
      <div class="sdot"></div>
      <span class="slabel">{report.get("malignancy_label","?")}</span>
    </div>
    <p class="desc">{report.get("malignancy_description","")}</p>
  </div>

  <div class="section">
    <div class="section-title">Confidence assessment</div>
    <p class="desc">{report.get("confidence_assessment","")}</p>
  </div>

  <div class="section">
    <div class="section-title">Probability breakdown</div>
    {bars_html}
  </div>

  <div class="section">
    <div class="section-title">Precautions</div>
    <ul>{precautions_html}</ul>
  </div>

  <div class="section">
    <div class="section-title">Recommended actions</div>
    <ul>{actions_html}</ul>
  </div>

  <div class="disclaimer">
    ⚠️ This report was generated by an AI model (EfficientNet-B0 trained on HAM10000).
    It is for <strong>educational and informational purposes only</strong> and does
    NOT constitute medical advice, diagnosis, or treatment.
    Always consult a qualified dermatologist or physician regarding any skin concern.
  </div>
</div>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# 5.  FLASK APP FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def create_app(model: nn.Module, device: torch.device, db_path: Path) -> Flask:
    app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

    @app.route("/")
    def index():
        html_path = BASE_DIR / "index.html"
        if html_path.exists():
            return send_from_directory(str(BASE_DIR), "index.html")
        return "<h2>index.html not found — place it next to app_combined.py</h2>", 404

    @app.route("/predict", methods=["POST"])
    def predict():
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded", "message": "Please attach an image file."}), 400

        file = request.files["file"]
        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        raw = file.read()
        if len(raw) > MAX_IMG_MB * 1024 * 1024:
            return jsonify({"error": f"File too large (max {MAX_IMG_MB} MB)"}), 413

        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            return jsonify({"error": "Cannot open image", "message": "Unsupported or corrupt image file."}), 400

        try:
            cls, confidence, all_probs = run_inference(pil_img, model, device)
        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": "Model inference failed", "message": str(e)}), 500

        report = build_report_data(cls, confidence, all_probs)

        thumb = pil_img.copy()
        thumb.thumbnail(THUMB_SIZE, Image.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=72)
        image_b64 = base64.b64encode(buf.getvalue()).decode()

        scan_id = db_save_scan(
            db_path, cls, confidence, all_probs,
            CLASS_NAMES, report, image_b64,
        )

        return jsonify({
            "id":         scan_id,
            "prediction": CLASS_DISPLAY.get(cls, cls),
            "cls_key":    cls,
            "confidence": confidence,
            "all_probs":  all_probs,
            "classes":    CLASS_NAMES,
            "report":     report,
            "image":      image_b64,
            "timestamp":  datetime.utcnow().isoformat(),
        })

    @app.route("/history", methods=["GET"])
    def history():
        return jsonify(db_all_scans(db_path))

    @app.route("/history/<int:scan_id>", methods=["DELETE"])
    def delete_scan(scan_id: int):
        return jsonify(db_delete_scan(db_path, scan_id))

    @app.route("/history/<int:scan_id>", methods=["GET"])
    def get_scan(scan_id: int):
        scan = db_get_scan(db_path, scan_id)
        if not scan:
            return jsonify({"error": "Scan not found"}), 404
        return jsonify(scan)

    @app.route("/history/clear", methods=["POST"])
    def clear_history():
        db_clear(db_path)
        return jsonify([])

    @app.route("/history/export", methods=["GET"])
    def export_history():
        scans   = db_all_scans(db_path)
        payload = json.dumps(scans, indent=2, ensure_ascii=False)
        buf     = io.BytesIO(payload.encode())
        buf.seek(0)
        fname = f"dermascan_history_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        return send_file(buf, mimetype="application/json",
                         as_attachment=True, download_name=fname)

    @app.route("/report/download", methods=["POST"])
    def download_report():
        data = request.get_json(force=True, silent=True) or {}
        cls_key     = data.get("cls_key") or _display_to_key(data.get("prediction", ""))
        confidence  = float(data.get("confidence", 0))
        all_probs   = data.get("all_probs", {})
        classes     = data.get("classes", CLASS_NAMES)
        report_data = data.get("report") or build_report_data(cls_key, confidence, all_probs)
        image_b64   = data.get("image", "")
        timestamp   = data.get("timestamp", datetime.utcnow().isoformat())

        html = build_html_report(cls_key, confidence, all_probs,
                                 classes, report_data, timestamp, image_b64)
        buf  = io.BytesIO(html.encode())
        buf.seek(0)
        fname = f"dermascan_report_{cls_key}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html"
        return send_file(buf, mimetype="text/html",
                         as_attachment=True, download_name=fname)

    @app.route("/report/download/<int:scan_id>", methods=["GET"])
    def download_history_report(scan_id: int):
        scan = db_get_scan(db_path, scan_id)
        if not scan:
            return jsonify({"error": "Scan not found"}), 404
        report_data = scan.get("report") or build_report_data(
            scan["prediction"], scan["confidence"], scan["all_probs"]
        )
        html = build_html_report(
            scan["prediction"], scan["confidence"], scan["all_probs"],
            scan["classes"], report_data, scan["timestamp"], scan.get("image", ""),
        )
        buf  = io.BytesIO(html.encode())
        buf.seek(0)
        fname = f"dermascan_report_{scan['prediction']}_{scan_id}.html"
        return send_file(buf, mimetype="text/html",
                         as_attachment=True, download_name=fname)

    @app.route("/disease_info", methods=["GET"])
    def disease_info():
        return jsonify(DISEASE_GUIDE)

    return app


def _display_to_key(display_name: str) -> str:
    reverse = {v.lower(): k for k, v in CLASS_DISPLAY.items()}
    return reverse.get(display_name.lower().strip(), "nv")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _find_checkpoint() -> Optional[str]:
    candidates = [
        "efficientnet_ham10000_best.pth",
        "efficientnet_ham10000_final.pth",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def _resolve_checkpoint(path: Path, label: str) -> Path:
    if path.exists():
        return path
    alt = BASE_DIR / "outputs" / "checkpoints" / path.name
    if alt.exists():
        return alt
    print(
        f"\n[ERROR] {label} checkpoint not found: {path}\n"
        f"Also checked: {alt}\n"
    )
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DermaScan AI — Flask server (single-model or cascade)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples — single-model mode:
  python app_combined.py
  python app_combined.py --ckpt efficientnet_ham10000_best.pth
  python app_combined.py --ckpt model.pth --temperature 2.0 --port 8080

Examples — cascade mode:
  python app_combined.py --cascade
  python app_combined.py --cascade --primary-ckpt efficientnet_ham10000_final.pth \\
                                   --verify-ckpt mel_nv_final.pth
  python app_combined.py --cascade --primary-temperature 2.0 --verify-temperature 2.0

Cascade rule: the primary (7-class) model runs first; the mel/nv verifier
only runs when the primary predicts melanoma, reducing false positives.

Temperature Scaling notes:
  Default T = 2.0 is a good starting point for EfficientNet-B0 / HAM10000.
  Tune on your validation set with calibrate_temperature(), then pass the
  result via --temperature (or --primary-temperature / --verify-temperature
  in cascade mode).  Accuracy and AUC are unaffected by T.
        """,
    )

    # ── Mode ──────────────────────────────────────────────────────────────────
    p.add_argument(
        "--cascade", action="store_true",
        help="Enable two-stage cascade mode (primary → mel/nv verifier).",
    )

    # ── Single-model args ─────────────────────────────────────────────────────
    single = p.add_argument_group("single-model mode")
    single.add_argument(
        "--ckpt", default=None,
        help="Path to .pth checkpoint (auto-detected if omitted). Ignored in --cascade mode.",
    )
    single.add_argument(
        "--temperature", type=float, default=2.0, metavar="T",
        help="Temperature for post-hoc calibration (default: 2.0). Ignored in --cascade mode.",
    )

    # ── Cascade args ──────────────────────────────────────────────────────────
    cascade = p.add_argument_group("cascade mode")
    cascade.add_argument(
        "--primary-ckpt", type=Path,
        default=Path("efficientnet_ham10000_final.pth"),
        help="Primary (7-class) checkpoint (default: efficientnet_ham10000_final.pth).",
    )
    cascade.add_argument(
        "--verify-ckpt", type=Path,
        default=Path("mel_nv_final.pth"),
        help="Mel/nv verifier checkpoint (default: mel_nv_final.pth).",
    )
    cascade.add_argument(
        "--primary-temperature", type=float, default=2.0,
        help="Temperature for the primary 7-class model (default: 2.0).",
    )
    cascade.add_argument(
        "--verify-temperature", type=float, default=2.0,
        help="Temperature for the mel/nv verifier (default: 2.0).",
    )

    # ── Shared server args ────────────────────────────────────────────────────
    p.add_argument("--port",  type=int,  default=5000)
    p.add_argument("--host",  default="127.0.0.1")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--debug", action="store_true", help="Flask debug mode.")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ─────────────────────────────────────────────────────────────────────────
    # CASCADE MODE
    # ─────────────────────────────────────────────────────────────────────────
    if args.cascade:
        if args.primary_temperature <= 0 or args.verify_temperature <= 0:
            print("\n[ERROR] Temperatures must be positive.\n")
            sys.exit(1)

        primary_ckpt = _resolve_checkpoint(args.primary_ckpt, "Primary")
        verify_ckpt  = _resolve_checkpoint(args.verify_ckpt,  "Verifier")

        primary  = load_model(str(primary_ckpt.resolve()), device, temperature=args.primary_temperature)
        verifier = load_model(str(verify_ckpt.resolve()),  device, temperature=args.verify_temperature)
        model    = CascadeMelanomaVerifier(primary, verifier).to(device).eval()

        init_db(DB_PATH)
        flask_app = create_app(model, device, DB_PATH)

        print(f"\n{'=' * 60}")
        print("  DermaScan AI — Cascade Flask server")
        print(f"{'=' * 60}")
        print(f"  Primary model : {primary_ckpt.resolve()}")
        print(f"  Verifier model: {verify_ckpt.resolve()}")
        print("  Cascade rule  : verify only when primary predicts melanoma")
        print(f"  Device        : {device}")
        print(f"  Database      : {DB_PATH}")
        print(f"  Calibration   : {model.T}")
        print(f"  URL           : http://{args.host}:{args.port}/")
        print(f"{'=' * 60}\n")

    # ─────────────────────────────────────────────────────────────────────────
    # SINGLE-MODEL MODE
    # ─────────────────────────────────────────────────────────────────────────
    else:
        if args.temperature <= 0:
            print(f"\n[ERROR] --temperature must be positive, got {args.temperature}\n")
            sys.exit(1)

        ckpt_str = args.ckpt or _find_checkpoint()
        if not ckpt_str:
            print(
                "\n[ERROR] No checkpoint found.\n"
                "Pass one explicitly:  python app_combined.py --ckpt efficientnet_ham10000_best.pth\n"
                "Or run from the folder that contains your .pth file.\n"
            )
            sys.exit(1)

        ckpt_path = Path(ckpt_str)
        if not ckpt_path.exists():
            print(f"\n[ERROR] File not found: {ckpt_path.resolve()}\n"
                  "Make sure the path is correct and you're running from the right folder.\n")
            sys.exit(1)

        model = load_model(str(ckpt_path.resolve()), device, temperature=args.temperature)
        init_db(DB_PATH)
        flask_app = create_app(model, device, DB_PATH)

        print(f"\n{'=' * 55}")
        print("  DermaScan AI — Flask server")
        print(f"{'=' * 55}")
        print(f"  Checkpoint   : {ckpt_path.resolve()}")
        print(f"  Device       : {device}")
        print(f"  Database     : {DB_PATH}")
        print(f"  Calibration  : Temperature Scaling  T = {model.T:.4f}")
        print(f"  URL          : http://{args.host}:{args.port}/")
        print(f"{'=' * 55}\n")
        print("  Place index.html in the same folder as app_combined.py")
        print("  then open the URL above in your browser.\n")

    flask_app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
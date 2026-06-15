# DermaScan AI — Skin Lesion Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![EfficientNet](https://img.shields.io/badge/Backbone-EfficientNet--B0-22c55e?style=flat)
![Dataset](https://img.shields.io/badge/Dataset-HAM10000-6366f1?style=flat)

**AI-powered dermoscopy image classification across 7 skin lesion types.**  
Built on EfficientNet-B0 with two-phase transfer learning, trained on the HAM10000 dataset.

</div>

---

## ⚠️ Medical Disclaimer

> This project is for **research and educational purposes only**. It is **not** a substitute for professional medical diagnosis. Always consult a qualified dermatologist for any skin concern.

---

## Overview

DermaScan AI classifies dermoscopy images into 7 diagnostic categories using a fine-tuned EfficientNet-B0 backbone. The system includes a Flask web application with a full frontend UI, a comprehensive evaluation suite, and targeted fixes for the mel/nv class confusion problem common in HAM10000 models.

### Detected Classes

| Code | Condition | Risk |
|------|-----------|------|
| `akiec` | Actinic Keratoses / Intraepithelial Carcinoma | Pre-malignant |
| `bcc` | Basal Cell Carcinoma | Malignant |
| `bkl` | Benign Keratosis-like Lesions | Benign |
| `df` | Dermatofibroma | Benign |
| `mel` | Melanoma | Malignant |
| `nv` | Melanocytic Nevi | Benign |
| `vasc` | Vascular Lesions | Benign |

---

## Repository Structure

```
skin-cancer--updated-py3.12/
│
├── training.ipynb               # Main training notebook (run on Kaggle/Colab GPU)
├── app.py                       # Flask backend — serves UI and all API endpoints
├── index.html                   # Frontend UI with live canvas background
├── evaluate_model.py            # Full evaluation suite — metrics, plots, error analysis
│
├── efficientnet_ham10000_best.pth    # Best checkpoint by validation loss
├── efficientnet_ham10000_final.pth   # Weights after final training epoch
│
└── eval_outputs/                # Auto-generated evaluation artifacts
    ├── eval_report.json
    ├── worst_errors.json
    ├── confusion_matrix.png
    ├── roc_curves.png
    ├── pr_curves.png
    ├── per_class_f1.png
    ├── calibration.png
    └── confidence_violin.png
```

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/dabhishek9035-ui/skin-cancer--updated-py3.12.git
cd skin-cancer--updated-py3.12

pip install torch torchvision flask pillow scikit-learn matplotlib seaborn tqdm tensorboard
```

### 2. Run the web app

```bash
python app.py
```

The app auto-detects your checkpoint (`efficientnet_ham10000_best.pth` or `efficientnet_ham10000_final.pth`) from the current directory. Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

To specify a checkpoint manually:

```bash
python app.py --ckpt efficientnet_ham10000_best.pth --port 5000
```

### 3. Run evaluation

```bash
python evaluate_model.py \
  --ckpt efficientnet_ham10000_best.pth \
  --data_dir skin-cancer-mnist-ham10000/dataset \
  --split val \
  --tta 4
```

This generates all plots and metrics inside `eval_outputs/`.

---

## Model Architecture

```
EfficientNet-B0 Backbone         4,007,548 params  (99.8%)
└── Conv stem + 8 MBConv stages
    └── AdaptiveAvgPool2d(1)

Custom Classification Head         663,047 params  (14.2%)
└── BatchNorm1d(1280)
    Dropout(0.3)
    Linear(1280 → 512)
    GELU
    BatchNorm1d(512)
    Dropout(0.15)
    Linear(512 → 7)

Total                            4,670,595 params
```

---

## Training Strategy

Training is split into two phases to protect ImageNet pretrained weights:

**Phase 1 — Head only (5 epochs)**
- Backbone frozen, only the classification head trains
- AdamW `lr=1e-3`, `ReduceLROnPlateau`
- Establishes a stable starting point before touching the backbone

**Phase 2 — Full fine-tuning (20 epochs)**
- All layers unfrozen with discriminative learning rates:
  - Stem blocks: `lr=1e-5`
  - Mid MBConv blocks: `lr=5e-5`
  - Head: `lr=1e-4`
- `OneCycleLR` scheduler (10% warmup + cosine decay)
- Mixed precision (AMP), gradient clipping, gradient accumulation (effective batch = 64)

### mel/nv Confusion Fixes

The HAM10000 dataset has severe class imbalance (nv = 67% of data), which causes models to over-predict melanoma. This repo applies six targeted fixes:

| Fix | Detail |
|-----|--------|
| Sqrt-damped sampler | `power=0.5` reduces mel/nv oversampling ratio from 6× to 2.5× |
| PairAwareFocalLoss | Asymmetric cost matrix: `mel→nv = 8×`, `nv→mel = 3×` |
| Lower focal gamma | `γ=1.0` (from 2.0) stops suppressing nv gradient |
| MixUp boosting | Forces `λ=0.5` blend for mel↔nv pairs at the decision boundary |
| Mel threshold | Requires ≥ 55% confidence to predict melanoma |
| ConfusionTracker | Logs mel miss rate and nv false alarm rate every epoch |

---
THIS IMBALANCE IS NOT YET FIXED IN THE MODEL. BUT IT PREDICTS OTHER CLASSES ACCURATELY

## Web App Features

| Feature | Description |
|---------|-------------|
| Image upload | Drag-and-drop or file browser |
| Camera capture | Live camera with one-click capture |
| Probability chart | Animated bar chart for all 7 classes |
| Clinical report | Risk level, precautions, recommended actions |
| Report download | Self-contained HTML report per scan |
| Scan history | SQLite-backed history with per-scan reports |
| Disease guide | Reference cards for all 7 conditions with symptom search |
| Export | Download full scan history as JSON |

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve frontend |
| `/predict` | POST | Run inference on uploaded image |
| `/history` | GET | List all saved scans |
| `/history/<id>` | DELETE | Delete a scan |
| `/history/clear` | POST | Delete all scans |
| `/history/export` | GET | Download history JSON |
| `/report/download` | POST | Download HTML report for current result |
| `/report/download/<id>` | GET | Download HTML report for a saved scan |
| `/disease_info` | GET | Get disease guide data |

---

## Evaluation Metrics

Running `evaluate_model.py` produces:

- **Scalar metrics:** Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Top-2/3 Accuracy, ROC-AUC (per-class + macro), Average Precision, Expected Calibration Error (ECE)
- **Per-class:** Precision, Recall, F1, AUC, AP
- **Plots:** Confusion matrix (raw + normalised), ROC curves, PR curves, per-class F1, reliability diagram, confidence violin plots
- **Error analysis:** Top-20 highest-confidence wrong predictions with file paths (`worst_errors.json`)

### Options

```bash
python evaluate_model.py --help

  --ckpt        Path to checkpoint (default: auto-detect)
  --data_dir    Path to HAM10000 dataset folder
  --split       val | train | all  (default: val)
  --tta         Test-time augmentation passes (0=off, 4 recommended)
  --out_dir     Output directory (default: eval_outputs/)
  --no_plots    Skip matplotlib output (metrics only)
  --device      auto | cpu | cuda
```

---

## Dataset

[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — Human Against Machine with 10000 training images.

| Class | Count | Share |
|-------|-------|-------|
| nv | 6,705 | 66.9% |
| bkl | 1,099 | 11.0% |
| mel | 1,113 | 11.1% |
| bcc | 514 | 5.1% |
| akiec | 327 | 3.3% |
| vasc | 142 | 1.4% |
| df | 115 | 1.1% |
| **Total** | **10,015** | |

Expected dataset structure:

```
skin-cancer-mnist-ham10000/
└── dataset/
    ├── akiec/
    ├── bcc/
    ├── bkl/
    ├── df/
    ├── mel/
    ├── nv/
    └── vasc/
```

---

## Training on Kaggle (Recommended)

1. Go to [kaggle.com/code](https://kaggle.com/code) → New Notebook
2. Add the HAM10000 dataset
3. Settings → Accelerator → **GPU T4 x2**
4. Upload `training.ipynb` and run all cells
5. Expected training time: ~2–3 min/epoch on T4

---

## Expected Performance

| Metric | Target |
|--------|--------|
| Val Accuracy | 84–88% |
| Macro F1 | 0.78–0.84 |
| Balanced Accuracy | 0.78–0.84 |
| mel F1 | ≥ 0.72 |
| nv F1 | ≥ 0.88 |
| mel→nv miss rate | 15–22% |
| nv→mel false alarm | 3–7% |

---

## Requirements

```
torch>=2.0
torchvision>=0.15
flask>=3.0
pillow>=9.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
tqdm>=4.65
tensorboard>=2.13
numpy>=1.24
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built by <a href="https://github.com/dabhishek9035-ui">dabhishek9035-ui</a> · HAM10000 dataset by Tschandl et al., 2018
</div>

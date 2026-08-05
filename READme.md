<div align="center">

# DermaScan AI

### AI-assisted dermoscopy image classification for HAM10000 skin lesion images

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-Web_App-000000?style=for-the-badge&logo=flask&logoColor=white">
  <img alt="EfficientNet" src="https://img.shields.io/badge/Backbone-EfficientNet--B0-22c55e?style=for-the-badge">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-HAM10000-6366f1?style=for-the-badge">
</p>

<p>
  <b>Upload or capture a skin lesion image, run local model inference, view class probabilities, save scan history, and download HTML reports.</b>
</p>

</div>

---

<div align="center">

| Web App | Model | Evaluation | Verifier |
| --- | --- | --- | --- |
| Flask + browser UI | EfficientNet-B0 | ROC, PR, calibration, errors | Optional mel/nv cascade |

</div>

---

## Medical Disclaimer

> This project is for research and educational use only. It is not a medical device, does not provide a diagnosis, and must not replace care from a qualified dermatologist or clinician.

## Overview

DermaScan AI is a local Flask application for classifying dermoscopy images across the 7 HAM10000 diagnostic categories. It serves a browser UI from `frontend/index.html`, performs inference in `backend/app.py`, stores scan history in SQLite, and can generate downloadable per-scan HTML reports.

The app supports two inference modes:

| Mode | Description |
| --- | --- |
| Single model | Runs one 7-class EfficientNet-B0 checkpoint. |
| Cascade | Runs the 7-class model first, then uses a melanoma-vs-nevus verifier only when the primary model predicts melanoma. |

## Detected Classes

| Code | Condition | Risk category |
| --- | --- | --- |
| `akiec` | Actinic Keratoses / Intraepithelial Carcinoma | Pre-malignant |
| `bcc` | Basal Cell Carcinoma | Malignant |
| `bkl` | Benign Keratosis-like Lesions | Benign |
| `df` | Dermatofibroma | Benign |
| `mel` | Melanoma | Malignant |
| `nv` | Melanocytic Nevi | Benign |
| `vasc` | Vascular Lesions | Benign |

## Repository Structure

```text
.
|-- backend/
|   |-- app.py                          # Flask backend, inference, reports, history API
|   `-- dermascan.db                    # Local SQLite scan history
|-- frontend/
|   `-- index.html                      # Frontend UI
|-- evaluate_model.py                   # 7-class checkpoint evaluation suite
|-- train_new.py                        # Melanoma-vs-nevus verifier trainer
|-- training.ipynb                      # Notebook training workflow
|-- models/
|   |-- efficientnet_ham10000_best.pth  # 7-class checkpoint
|   |-- efficientnet_ham10000_final.pth # 7-class checkpoint
|   `-- mel_nv_final.pth                # Optional mel/nv verifier checkpoint
|-- eval_outputs/                       # Evaluation plots and reports
|-- outputs/                            # Training outputs/checkpoints
`-- skin-cancer-mnist-ham10000/         # Local HAM10000 dataset copy
```

## Quickstart

### 1. Install dependencies

```bash
pip install flask torch torchvision pillow numpy scikit-learn matplotlib seaborn tqdm tensorboard
```

### 2. Run the web app

```bash
python backend/app.py
```

Open the app in your browser:

```text
http://127.0.0.1:5000/
```

### 3. Run with an explicit checkpoint

```bash
python backend/app.py --ckpt models/efficientnet_ham10000_best.pth --port 5000
python backend/app.py --ckpt models/efficientnet_ham10000_final.pth --temperature 2.0 --device cpu
```

`backend/app.py` auto-detects a `.pth` checkpoint in `models/` when `--ckpt` is omitted.

## Cascade Mode

Cascade mode is useful for the common HAM10000 melanoma-vs-nevus confusion problem.

```bash
python backend/app.py --cascade
```

With explicit checkpoints:

```bash
python backend/app.py --cascade ^
  --primary-ckpt models/efficientnet_ham10000_final.pth ^
  --verify-ckpt models/mel_nv_final.pth ^
  --primary-temperature 2.0 ^
  --verify-temperature 2.0
```

On macOS/Linux shells, replace `^` with `\` for line continuation.

<details>
<summary><b>How the cascade works</b></summary>

1. The uploaded image is passed to the primary 7-class model.
2. If the primary prediction is not `mel`, the app returns the primary result.
3. If the primary prediction is `mel`, the mel/nv verifier runs as a second stage.
4. The app returns calibrated probabilities and stores the scan in local history.

</details>

> Note: HAM10000 is strongly imbalanced, especially between `mel` and `nv`. The cascade/verifier workflow is intended to reduce that confusion, but it should still be treated as experimental and reviewed carefully.

## Web App Features

| Feature | Description |
| --- | --- |
| Image upload | Drag-and-drop or file picker workflow. |
| Camera capture | Capture an image directly from the browser. |
| Probability chart | Displays all 7 class probabilities. |
| Clinical-style report | Shows risk labels, guidance, and recommended next steps. |
| Report download | Produces self-contained HTML reports. |
| Scan history | Saves local results in `backend/dermascan.db`. |
| Disease guide | Serves condition reference data from the Flask API. |
| Export | Downloads scan history as JSON. |

## API Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Serve the frontend. |
| `/predict` | POST | Run inference for an uploaded image and save the scan. |
| `/history` | GET | List saved scans. |
| `/history/<id>` | GET | Fetch one saved scan. |
| `/history/<id>` | DELETE | Delete one saved scan. |
| `/history/clear` | POST | Clear scan history. |
| `/history/export` | GET | Download scan history as JSON. |
| `/report/download` | POST | Download a report for the current result. |
| `/report/download/<id>` | GET | Download a report for a saved scan. |
| `/disease_info` | GET | Return disease guide data. |

## Dataset

The 7-class evaluator expects an ImageFolder-style HAM10000 dataset:

```text
skin-cancer-mnist-ham10000/
`-- dataset/
    |-- akiec/
    |-- bcc/
    |-- bkl/
    |-- df/
    |-- mel/
    |-- nv/
    `-- vasc/
```

`train_new.py` can also use `HAM10000_metadata.csv` when it is present under `skin-cancer-mnist-ham10000/`.

## Evaluate a 7-Class Checkpoint

```bash
python evaluate_model.py --ckpt efficientnet_ham10000_best.pth --data_dir skin-cancer-mnist-ham10000/dataset --split val --tta 4
```

Evaluation writes metrics and plots into `eval_outputs/`, including confusion matrices, ROC curves, PR curves, per-class F1 charts, calibration plots, confidence violin plots, and high-confidence error examples.

<details>
<summary><b>Evaluation options</b></summary>

```text
--ckpt        Path to checkpoint; auto-detected from models/ when omitted
--data_dir    Dataset folder, default skin-cancer-mnist-ham10000/dataset
--split       val, train, all, or test depending on the dataset layout
--batch_size  Batch size, default 64
--tta         Test-time augmentation passes
--out_dir     Output folder, default eval_outputs/
--no_plots    Skip plot generation
--device      auto, cpu, or cuda
```

</details>

## Train the Mel/NV Verifier

`train_new.py` trains an app-compatible binary verifier for melanoma-vs-nevus decisions. It initializes from the 7-class checkpoint when compatible and writes checkpoints under `outputs/checkpoints/`.

```bash
python train_new.py --epochs 20 --batch-size 32
```

The script saves:

```text
outputs/checkpoints/mel_nv_best.pth
outputs/checkpoints/mel_nv_final.pth
outputs/checkpoints/mel_nv_training_summary.json
```

Use the verifier in the app:

```bash
python backend/app.py --cascade --verify-ckpt outputs/checkpoints/mel_nv_best.pth
```

<details>
<summary><b>Verifier training options</b></summary>

```text
--data-dir          Dataset root, default skin-cancer-mnist-ham10000
--out-dir           Output directory, default outputs/checkpoints
--init-ckpt         Initial 7-class checkpoint
--freeze-epochs     Number of head-only warmup epochs
--val-size          Validation split fraction
--min-mel-recall    Minimum melanoma recall target for threshold tuning
--cpu               Force CPU training
```

</details>

## Model Notes

The primary classifier uses EfficientNet-B0 with an app-compatible classification head:

```text
EfficientNet-B0 backbone
AdaptiveAvgPool2d(1)
BatchNorm1d
Dropout
Linear -> GELU -> BatchNorm1d -> Dropout
Linear -> 7 classes
```

Temperature scaling is applied before softmax for confidence calibration. It changes the probability distribution but does not change the raw argmax ordering of a single model.

## Generated Files

| Path | Purpose |
| --- | --- |
| `backend/dermascan.db` | Local scan history database. |
| `frontend/index.html` | Browser UI shell. |
| `models/` | Primary and verifier checkpoints. |
| `eval_outputs/` | Evaluation plots and JSON reports. |
| `outputs/` | Training checkpoints and summaries. |
| `skin-cancer-mnist-ham10000/` | Local dataset copy. |

These files are typically not committed unless you intentionally want to publish them.

## License

No license file is currently included in this workspace. Add a `LICENSE` file before publishing if you want others to reuse the project under specific terms.

---

<div align="center">

Built for local experimentation with PyTorch, Flask, and HAM10000.

</div>

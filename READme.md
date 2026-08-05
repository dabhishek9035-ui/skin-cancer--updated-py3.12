# DermaScan AI

AI-assisted dermoscopy image classification for HAM10000 skin lesion images.

DermaScan AI is a local Flask app that:
- serves a browser UI from `frontend/index.html`
- runs inference in `backend/app.py`
- stores scan history in `backend/dermascan.db`
- loads checkpoints from `models/`
- can train a melanoma-vs-nevus verifier from `training/train_nv_mel.py`

## What this repo contains

```text
.
|-- backend/
|   |-- app.py
|   `-- dermascan.db
|-- frontend/
|   `-- index.html
|-- models/
|   |-- efficientnet_ham10000_best.pth
|   |-- efficientnet_ham10000_final.pth
|   `-- mel_nv_final.pth
|-- outputs/
|   |-- checkpoints/
|   |-- tensorboard/
|   `-- training_log.csv
|-- skin-cancer-mnist-ham10000/
|   |-- dataset/
|   |-- HAM10000_images_part_1/
|   `-- HAM10000_images_part_2/
`-- training/
    |-- train_nv_mel.py
    `-- training.ipynb
```

## Overview

The app supports two inference modes:

- Single model: runs one 7-class EfficientNet-B0 checkpoint.
- Cascade: runs the 7-class model first, then calls the mel/nv verifier only if the primary model predicts melanoma.

The main class labels are:

| Code | Condition |
| --- | --- |
| `akiec` | Actinic Keratoses / Intraepithelial Carcinoma |
| `bcc` | Basal Cell Carcinoma |
| `bkl` | Benign Keratosis-like Lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic Nevi |
| `vasc` | Vascular Lesions |

## Requirements

For the web app:

```bash
pip install flask torch torchvision pillow
```

For training the verifier:

```bash
pip install numpy scikit-learn matplotlib seaborn tqdm tensorboard
```

## Run the app

From the repository root:

```bash
python backend/app.py
```

Open:

```text
http://127.0.0.1:5000/
```

### Use a specific checkpoint

```bash
python backend/app.py --ckpt models/efficientnet_ham10000_best.pth --port 5000
python backend/app.py --ckpt models/efficientnet_ham10000_final.pth --temperature 2.0 --device cpu
```

If `--ckpt` is omitted, `backend/app.py` auto-detects a checkpoint from `models/`.

### Cascade mode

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

On macOS and Linux shells, replace `^` with `\`.

Cascade flow:

1. The uploaded image is sent to the primary 7-class model.
2. If the result is not melanoma, the app returns that prediction immediately.
3. If the result is melanoma, the mel/nv verifier runs as a second stage.
4. The app returns the final prediction and stores the scan in local history.

## Backend API

`backend/app.py` exposes these routes:

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Serve the frontend shell. |
| `/predict` | POST | Run inference for an uploaded image. |
| `/history` | GET | List saved scans. |
| `/history/<id>` | GET | Fetch one saved scan. |
| `/history/<id>` | DELETE | Delete one saved scan. |
| `/history/clear` | POST | Clear all scan history. |
| `/history/export` | GET | Download scan history as JSON. |
| `/report/download` | POST | Download a report for the current result. |
| `/report/download/<id>` | GET | Download a report for a saved scan. |
| `/disease_info` | GET | Return disease guidance data. |

## Training the verifier

`training/train_nv_mel.py` trains a mel/nv-only verifier that stays compatible with the app's 7-output head.

Default training usage:

```bash
python training/train_nv_mel.py --epochs 20 --batch-size 32
```

Useful arguments:

```text
--data-dir          Dataset root, default skin-cancer-mnist-ham10000
--out-dir           Output directory, default outputs/checkpoints
--init-ckpt         Initial 7-class checkpoint
--epochs            Total number of epochs
--freeze-epochs     Warmup epochs with the backbone frozen
--batch-size        Training batch size
--val-size          Validation split fraction
--min-mel-recall    Threshold target used during tuning
--cpu               Force CPU training
```

The script writes checkpoints and logs under `outputs/checkpoints/`, plus TensorBoard traces and `training_log.csv` under `outputs/`.

## Dataset layout

The verifier expects a local HAM10000 copy under `skin-cancer-mnist-ham10000/`. The script looks for:

- `skin-cancer-mnist-ham10000/dataset/`
- `skin-cancer-mnist-ham10000/HAM10000_images_part_1/`
- `skin-cancer-mnist-ham10000/HAM10000_images_part_2/`

If `HAM10000_metadata.csv` is available in that folder, the training script uses it. Otherwise it falls back to the image folders.

## Generated files

- `backend/dermascan.db` stores local scan history.
- `outputs/checkpoints/` stores trained verifier checkpoints.
- `outputs/tensorboard/` stores TensorBoard runs.
- `outputs/training_log.csv` stores the training log.

These files are typically generated locally and do not need to be committed unless you specifically want to share them.


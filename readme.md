# Multimodal Respiratory Screening

A college mini-project: a chest X-ray disease screening module and a lung-sound classification module, served through a FastAPI web app with doctor login, Grad-CAM explanations, PDF reports, scan history and an analytics dashboard.

> **Academic prototype. Not a medical device.** It must not be used for diagnosis or treatment decisions.

## Contents

- [What it does](#what-it-does)
- [Important notes](#important-notes)
- [Results](#results)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Data](#data)
- [Pipeline](#pipeline)
- [Running the web app](#running-the-web-app)
- [Web app features](#web-app-features)
- [Evaluation graphs](#evaluation-graphs)
- [Limitations](#limitations)
- [Deployment checklist](#deployment-checklist)
- [Credits](#credits)

## What it does

**X-ray module.** Reads a chest X-ray and scores 14 thoracic diseases at once (multi-label): Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia. It gives:

- a per-disease score compared with a per-disease threshold (90% specificity on validation),
- a Grad-CAM heatmap for any chosen disease,
- a normal vs abnormal verdict from two methods: an unsupervised Isolation Forest (from the base paper) and the supervised maximum disease probability,
- a pie chart of the findings that crossed their thresholds.

**Lung-sound module.** Classifies a WAV recording into four classes: Bronchiectasis, COPD, Healthy, Other Respiratory Infection. It averages predictions over up to six 5-second windows.

**The two modules are independent.** No public dataset pairs a chest X-ray and a lung sound for the same patient, so they are not fused.

**Base paper:** *Unsupervised Lung Anomaly Detection from Chest Radiographs for Curative Care using Isolation Forest Algorithm* (Mary Shyni H., Chitra E.). This project extends it with an audio module, three CNNs, Grad-CAM, per-disease thresholds and a web application.

## Important notes

- **Trained models and results are not in this repository.** `outputs/` (checkpoints, thresholds, features, Isolation Forest files, CSV/JSON results) and `data/splits/` are git-ignored. To run the app you must either regenerate them with the pipeline below or copy them in from the original machine.
- **The database and scan history are not in the repository** (`data/app.db`, `data/history/`). Create a doctor account locally (see below).
- All numbers below come from a **single training seed** with no confidence intervals.

## Results

### X-ray: mean AUROC over 14 diseases

| Model | Validation | Test (22,294 images) |
|---|---|---|
| ResNet-18 | 0.8223 | 0.8177 |
| MobileNetV2 | 0.8302 | 0.8285 |
| DenseNet-121 | 0.8410 | 0.8339 |

Validation scores were used to pick the best checkpoint (epochs 5 / 4 / 7). The gap between DenseNet-121 and MobileNetV2 (about 0.005) is not significant with one seed. A mean AUROC of about 0.83 is within the published range for ChestX-ray14 (about 0.82 to 0.85). **90 to 95% accuracy is not a valid target on this dataset** because the labels are noisy and imbalanced.

### Normal vs abnormal (DenseNet-121 features, test set)

| Method | AUROC | Accuracy |
|---|---|---|
| Isolation Forest (unsupervised) | 0.643 | 61.2% |
| Max disease probability (supervised) | 0.752 | 69.8% |
| Predict "all normal" (reference) | n/a | about 54% |

### Final decision rule

A scan is abnormal only if at least one disease crosses its own threshold **and** the max-probability gate passes.

| Model | Normal called normal | Abnormal flagged |
|---|---|---|
| DenseNet-121 | 64.3% | 76.7% |
| MobileNetV2 | 65.5% | 74.1% |
| ResNet-18 | 65.6% | 73.1% |

"Flagged" means at least one finding was raised, not that the correct disease was named. About one in three normal images is still flagged. Isolation Forest results for MobileNetV2 and ResNet-18 are in `outputs/anomaly_summary.csv` after you run the pipeline.

### Lung sound (cycle-level test)

Accuracy 0.90, macro-F1 0.56. F1 by class: COPD 0.95, Healthy 0.61, Bronchiectasis 0.38, Other 0.28. COPD is about 77% of the data, so accuracy is inflated; Bronchiectasis and Other are unreliable.

## Project structure

```
multimodal-project/
├── src/
│   ├── config.py              paths, disease list, seed
│   ├── xray_preprocess.py     X-ray preprocessing
│   ├── audio_preprocess.py    audio cycle extraction and features
│   ├── datasets.py            PyTorch datasets
│   ├── models.py              ResNet-18, MobileNetV2, DenseNet-121, AudioCNN
│   ├── train_xray.py          X-ray training (saves history CSV and graphs)
│   ├── train_audio.py         audio CNN training
│   ├── model_utils.py         load_model, head_of, cam_layer, gradcam
│   ├── extract_features.py    CNN features and probabilities per split
│   ├── isolation_forest.py    Isolation Forest on No Finding features
│   ├── thresholds.py          per-disease thresholds at 90% specificity
│   ├── eval_decision.py       final decision-rule evaluation
│   ├── make_summary.py        outputs/anomaly_summary.csv
│   └── anomaly_variants.py    optional PCA / Mahalanobis check
├── evaluate_xray.py           test AUROC per disease
├── plot_val_test.py           validation vs test AUROC bar chart
├── plot_eval.py               ROC curves and per-disease AUROC charts
├── plot_history.py            training curves (needs saved history)
├── server.py                  FastAPI backend
├── auth_db.py                 SQLite users, PBKDF2 hashing
├── report_pdf.py              PDF report (reportlab)
├── create_doctor.py           create or reset a doctor account
├── make_demo_samples.py       picks demo X-rays and WAVs
├── web/index.html             single-file frontend
├── app.py                     older Streamlit version (fallback)
├── data/                      raw, processed, splits, app.db, history (git-ignored parts)
└── outputs/                   models, thresholds, features, results (git-ignored)
```

`server.py`, `auth_db.py`, `report_pdf.py` and `create_doctor.py` **must stay in the project root**. A copy of `report_pdf.py` inside `src/` shadows the root one and causes an ImportError.

## Setup

Tested on Windows with PowerShell, an RTX 4050 (6 GB) and CUDA PyTorch (cu126).

```powershell
cd C:\projects\multimodal-project
python -m venv venv
venv\Scripts\activate
# install CUDA PyTorch from pytorch.org for your CUDA version, then:
pip install torchvision numpy pandas scikit-learn opencv-python librosa soundfile matplotlib tqdm pyyaml grad-cam streamlit joblib fastapi uvicorn python-multipart reportlab
```

Training needs a CUDA GPU (`train_xray.py` uses `cuda`).

## Data

Both datasets are public and must be downloaded separately. They are not included.

- **X-ray: NIH ChestX-ray14.** 112,120 images, 14 labels. Patient-level split: train 78,873 / validation 10,953 / test 22,294. About 54% are No Finding. Labels are text-mined from radiology reports and are noisy.
- **Audio: ICBHI 2017 Respiratory Sound Database.** 920 recordings cut into 6,898 respiratory cycles, patient-level 70/10/20 split, merged into four classes.

Place the raw files where `src/config.py` expects them.

## Pipeline

Run from the project root with the virtual environment active. Check each script's `--help` for options, since model names are `resnet18`, `mobilenet_v2` and `densenet121`.

```powershell
# 1. Preprocess
python src/xray_preprocess.py
python src/audio_preprocess.py

# 2. Train X-ray models (repeat per model)
python -m src.train_xray --model densenet121 --epochs 8
python -m src.train_audio

# 3. Features and normal-vs-abnormal detection (repeat per model)
python src/extract_features.py --model densenet121
python src/isolation_forest.py --model densenet121
python src/thresholds.py

# 4. Evaluation
python evaluate_xray.py
python src/eval_decision.py
python src/make_summary.py
```

The exact launch style (`python -m src.x` or `python src/x.py`) depends on the script's imports; use the form that works for each file in your copy. The training script now saves per-epoch history to `outputs/training_history/` and four line graphs (loss, accuracy, validation AUROC, per-disease AUROC) to `outputs/graphs/`. Training speed: ResNet-18 about 163 s/epoch, DenseNet-121 about 495 s/epoch.

## Running the web app

```powershell
python create_doctor.py            # create a doctor account (prompts for username and password)
uvicorn server:app --port 8000     # main-model mode (DenseNet-121 only)
```

Research mode, with the three-model selector and "compare all models":

```powershell
$env:RESEARCH_MODE="1"; uvicorn server:app --port 8000
```

Open http://localhost:8000. Accounts can only be created through `create_doctor.py`. Re-running it with an existing username **resets that password** and keeps the scan history.

Optional demo data: `python make_demo_samples.py` copies sample X-rays and WAVs into `demo_samples/`. These samples were picked because the model handles them clearly, so they are not an accuracy measure.

## Web app features

- **Login:** cookie session (8 hours), 5 failed attempts lock the account for 5 minutes, PBKDF2 password hashing.
- **New scan:** patient reference ID (not a name), X-ray upload, verdict, Grad-CAM viewer with opacity slider (click a finding row to change the heatmap), disease scores against thresholds, both normal-vs-abnormal gauges, a **pie chart of flagged findings**, and "Generate report".
- **PDF report:** patient reference, doctor, date, model, images, disease scores against thresholds, anomaly scores, disclaimers and a "Reviewed by" line.
- **History:** each doctor sees only their own scans, with View (pie chart included), PDF and Delete.
- **Analytics:** algorithm comparison matrix, per-disease AUROC heat matrix, AUROC bars, max-probability score histogram, test label distribution, and the doctor's own scan counts.
- **Lung sound:** WAV upload, waveform, class probabilities, averaged over up to six 5-second windows. Results are not saved to history.
- **Compare all models** (research mode only): a matrix of every model's scores on one scan.

The pie chart shows each flagged finding's share of the total model score among flagged findings only. The 14 diseases are scored independently, so it is **not** a diagnosis probability or a prevalence split.

## Evaluation graphs

```powershell
python plot_val_test.py     # validation vs test AUROC per model
python plot_eval.py         # ROC curves and per-disease AUROC from saved test predictions
```

Outputs go to `outputs/figures/`. `plot_eval.py` first recomputes the mean AUROCs and compares them with the reported values; if they do not match, do not use the graphs. `plot_history.py` draws training curves from `outputs/training_history/` or from a saved console log, but per-epoch history was not saved for the original final runs.

## Limitations

- No patient-paired X-ray and audio data, so no fusion.
- ChestX-ray14 labels are noisy; AUROC about 0.83 is within the published range.
- Single seed, no confidence intervals; the DenseNet-121 vs MobileNetV2 gap is not significant.
- Class imbalance: Hernia (227 positives) and Pneumonia (1,431) on the X-ray side, and COPD at about 77% of the audio data.
- Isolation Forest is weak on 1,024-dimensional disease-trained features.
- Probabilities are uncalibrated (weighted loss), so they are rankings, not risks.
- About one third of normal test images are still flagged.
- The audio app uses fixed 5-second windows, while training used annotated respiratory cycles.
- Grad-CAM shows model attention, not verified lesion locations.
- Per-epoch training curves were not saved for the original final runs.

## Deployment checklist

Deployment is not done. Before putting this online:

- serve over HTTPS and set `secure=True` on the session cookie,
- sessions are held in memory and lost on restart; use persistent storage,
- the server handles one request at a time (a lock); add proper concurrency,
- use the single main model (DenseNet-121), without research mode,
- make sure `data/app.db` and `data/history/` are git-ignored and never pushed.

## Credits

- Base paper: Mary Shyni H. and Chitra E., *Unsupervised Lung Anomaly Detection from Chest Radiographs for Curative Care using Isolation Forest Algorithm*.
- Datasets: NIH ChestX-ray14 and the ICBHI 2017 Respiratory Sound Database.
- Libraries: PyTorch, torchvision, scikit-learn, librosa, pytorch-grad-cam, FastAPI, reportlab.
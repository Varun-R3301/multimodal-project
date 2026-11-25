# Multimodal Respiratory Screening (mini-project)

Chest X-ray (14-disease multi-label CNN, Grad-CAM, anomaly scoring) and lung-sound classification, served in a local Streamlit app. The two modules are independent: no public dataset pairs X-ray and lung sound from the same patient, so there is no fusion.

Base paper: "Unsupervised Lung Anomaly Detection from Chest Radiographs for Curative Care using Isolation Forest Algorithm" (Mary Shyni H., Chitra E.).
Extensions: audio module, three CNNs (ResNet-18, MobileNetV2, DenseNet-121), Grad-CAM, per-disease thresholds, web app.

## Setup
```
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
```
Data (not included): NIH ChestX-ray14 into `data/raw/xray/` and ICBHI 2017 into `data/raw/audio/`.

## Pipeline
```
python setup_folders.py
python src/xray_preprocess.py
python src/audio_preprocess.py
python src/train_xray.py --model densenet121 --epochs 8 --batch 16   # repeat for resnet18, mobilenet_v2
python src/train_audio.py
python evaluate_xray.py
python src/extract_features.py --model densenet121                    # repeat for the other two
python src/isolation_forest.py --model densenet121
python src/thresholds.py
python src/make_summary.py
streamlit run app.py
```

## Data
- X-ray: 112,120 images, patient-level split: train 78,873 / val 10,953 / test 22,294.
- Audio: 6,898 respiratory cycles, patient-level split 70/10/20. Classes merged to 4 (COPD, Healthy, Bronchiectasis, Other_Respiratory_Infection) because rare classes were missing from val/test.

## Results
### X-ray: test AUROC (22,294 images, single seed)
| | ResNet-18 | MobileNetV2 | DenseNet-121 |
|---|---|---|---|
| Mean AUROC | 0.8177 | 0.8285 | 0.8339 |
| Weakest label | Infiltration 0.698 | Infiltration 0.704 | Infiltration 0.704 |
| Strongest label | Cardiomegaly 0.906 | Emphysema 0.920 | Emphysema 0.926 |

Full per-disease table: `outputs/xray_test_results.csv`. DenseNet-121 is slightly higher; the gap to MobileNetV2 (about 0.005) is small, with no confidence intervals. MobileNetV2 is about 3x faster to train.

### Normal vs abnormal (test)
DenseNet-121 features: Isolation Forest AUROC 0.643 (accuracy 61.2%); supervised max-disease-probability AUROC 0.752 (accuracy 69.8%).
All three models: see `outputs/anomaly_summary.csv` (paste here).
About 54% of images are No_Finding, so predicting "normal" for everything scores about 54% accuracy. AUROC is the main metric.

### Lung sound (cycle-level test)
Accuracy 0.90, macro-F1 0.56. F1: COPD 0.95, Healthy 0.61, Bronchiectasis 0.38, Other 0.28 (test has only URTI, 57 cycles).

## Limitations
- No patient-paired X-ray/audio data, so the modules are not fused.
- ChestX-ray14 labels are text-mined and noisy. AUROC of about 0.83 is within the published range, and 90-95% accuracy is not a meaningful target (per-label accuracy is inflated by negatives).
- Heavy class imbalance (Hernia has 227 positives; COPD is about 77% of audio).
- Isolation Forest is unsupervised and weak on 1024-d features trained for disease separation.
- Per-disease thresholds (90% specificity on val) still flag roughly a third of normal test images.
- The audio app uses fixed 5 s windows, while training used annotated respiratory cycles.
- Probabilities are uncalibrated (pos_weight loss).
- Academic prototype, not a medical device.
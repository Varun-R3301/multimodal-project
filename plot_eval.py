import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
try:
    from src.config import DISEASES
except Exception:
    DISEASES = ["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia",
                "Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis","Pleural_Thickening","Hernia"]

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2", "densenet121": "DenseNet-121"}
REPORTED = {"resnet18": 0.8177, "mobilenet_v2": 0.8285, "densenet121": 0.8339}

df = pd.read_csv(ROOT / "data/splits/xray_test.csv")
Y = df[DISEASES].values.astype(int)
P, A = {}, {}
for m in NAMES:
    P[m] = np.load(ROOT / f"outputs/test_probs_{m}.npy")
    assert P[m].shape == Y.shape, f"{m}: probs {P[m].shape} vs labels {Y.shape}"
    A[m] = [roc_auc_score(Y[:, i], P[m][:, i]) for i in range(len(DISEASES))]
    print(f"{NAMES[m]}: mean AUROC {np.mean(A[m]):.4f} (reported {REPORTED[m]})")
# if these do not match the reported values, row order or label columns are misaligned: stop

# 1. per-disease ROC curves, DenseNet-121
fig, ax = plt.subplots(figsize=(8, 7))
for i, d in enumerate(DISEASES):
    fpr, tpr, _ = roc_curve(Y[:, i], P["mobilenet_v2"][:, i])
    ax.plot(fpr, tpr, lw=1.3, label=f"{d} ({A['mobilenet_v2'][i]:.2f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set(title="MobileNetV2: ROC per disease (test set, 22,294 images)",
       xlabel="False positive rate", ylabel="True positive rate")
ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "roc_per_disease_mobilenet_v2.png", dpi=250); plt.close(fig)

# 2. normal vs abnormal ROC (max disease probability), all models
ab = (Y.sum(1) > 0).astype(int)
fig, ax = plt.subplots(figsize=(6.5, 6))
for m in NAMES:
    s = P[m].max(1)
    fpr, tpr, _ = roc_curve(ab, s)
    ax.plot(fpr, tpr, label=f"{NAMES[m]} (AUROC {roc_auc_score(ab, s):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set(title="Normal vs abnormal: ROC (max disease probability)", xlabel="False positive rate", ylabel="True positive rate")
ax.legend(loc="lower right"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "roc_normal_vs_abnormal.png", dpi=250); plt.close(fig)

# 3. per-disease AUROC, all models
fig, ax = plt.subplots(figsize=(12, 5)); x = np.arange(len(DISEASES)); w = 0.27
for k, m in enumerate(NAMES):
    ax.bar(x + (k - 1) * w, A[m], w, label=NAMES[m])
ax.set_xticks(x); ax.set_xticklabels(DISEASES, rotation=40, ha="right")
ax.set(ylim=(0.6, 1.0), ylabel="AUROC", title="Per-disease test AUROC (single seed)")
ax.legend(); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "per_disease_auroc.png", dpi=250); plt.close(fig)
print("saved to", OUT)
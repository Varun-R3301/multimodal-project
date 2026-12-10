import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
try:
    from src.config import DISEASES
except Exception:
    DISEASES = ["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia",
                "Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis","Pleural_Thickening","Hernia"]

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2", "densenet121": "DenseNet-121"}
REP_VAL = {"resnet18": 0.8223, "mobilenet_v2": 0.8302, "densenet121": 0.8410}

Y = {s: pd.read_csv(ROOT / f"data/splits/xray_{s}.csv")[DISEASES].values.astype(int) for s in ("train", "val", "test")}

def aucs(y, p):
    return [roc_auc_score(y[:, i], p[:, i]) for i in range(len(DISEASES)) if 0 < y[:, i].sum() < len(y)]

R, D = {}, {}
for m in NAMES:
    P = {"train": np.load(ROOT / f"outputs/probs_{m}_train.npy"),
         "val":   np.load(ROOT / f"outputs/probs_{m}_val.npy"),
         "test":  np.load(ROOT / f"outputs/test_probs_{m}.npy")}
    for s in P:
        assert P[s].shape == Y[s].shape, f"{m} {s}: {P[s].shape} vs {Y[s].shape}"
    a = {s: aucs(Y[s], P[s]) for s in P}
    R[m] = {s: float(np.mean(a[s])) for s in a}
    D[m] = a
    print(f"{NAMES[m]}: train {R[m]['train']:.4f}  val {R[m]['val']:.4f} (reported {REP_VAL[m]})  test {R[m]['test']:.4f}")
# if val does not match the reported value, the row order is misaligned: do not use the graphs

# 1. mean AUROC: train vs val vs test
fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.arange(3); w = 0.26
for k, (s, c) in enumerate([("train", "#7e97aa"), ("val", "#0e7c86"), ("test", "#b85f00")]):
    v = [R[m][s] for m in NAMES]
    bars = ax.bar(x + (k - 1) * w, v, w, label=s.capitalize(), color=c)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + .003, f"{b.get_height():.3f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(list(NAMES.values()))
ax.set(ylim=(0.7, 1.0), ylabel="Mean AUROC (14 diseases)", title="Training vs validation vs test AUROC (best checkpoint, single seed)")
ax.legend(loc="upper right"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "train_val_test_auroc.png", dpi=250); plt.close(fig)

# 2. per-disease train vs val, DenseNet-121
m = "densenet121"; x = np.arange(len(D[m]["train"])); w = 0.38
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - w/2, D[m]["train"], w, label="Train", color="#7e97aa")
ax.bar(x + w/2, D[m]["val"], w, label="Validation", color="#0e7c86")
ax.set_xticks(x); ax.set_xticklabels(DISEASES[:len(x)], rotation=40, ha="right")
ax.set(ylim=(0.6, 1.0), ylabel="AUROC", title="DenseNet-121: per-disease AUROC, train vs validation")
ax.legend(); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "train_vs_val_per_disease_densenet121.png", dpi=250); plt.close(fig)
print("saved to", OUT)
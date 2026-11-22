import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from config import DISEASES
from sklearn.metrics import roc_curve

y = pd.read_csv("data/splits/xray_val.csv")[DISEASES].values
for n in ["densenet121", "mobilenet_v2", "resnet18"]:
    f = f"outputs/probs_{n}_val.npy"
    if not os.path.exists(f): print("skip", n, "(run extract_features first)"); continue
    P = np.load(f); th = {}
    for i, d in enumerate(DISEASES):
        fpr, tpr, t = roc_curve(y[:, i], P[:, i]); th[d] = float(t[np.where(fpr <= 0.10)[0][-1]])
    json.dump(th, open(f"outputs/disease_thresholds_{n}.json", "w"), indent=1); print(n, "ok")
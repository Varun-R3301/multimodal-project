import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from config import DISEASES
for n in ["densenet121", "mobilenet_v2", "resnet18"]:
    th = json.load(open(f"outputs/disease_thresholds_{n}.json"))
    gt = json.load(open(f"outputs/anomaly_results_{n}.json"))["max_disease_prob"]["threshold"]
    P = np.load(f"outputs/probs_{n}_test.npy"); df = pd.read_csv("data/splits/xray_test.csv")
    flag = (P >= np.array([th[d] for d in DISEASES])).any(1) & (P.max(1) > gt)
    nf = df["No_Finding"].values == 1
    print(n, "normal images called normal:", round((~flag[nf]).mean(), 3),
          "| abnormal images flagged:", round(flag[~nf].mean(), 3))
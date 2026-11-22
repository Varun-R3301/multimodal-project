import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from config import DISEASES
nf = pd.read_csv("data/splits/xray_test.csv")["No_Finding"].values == 1
rows = []
for n in ["densenet121", "mobilenet_v2", "resnet18"]:
    a = json.load(open(f"outputs/anomaly_results_{n}.json"))
    th = json.load(open(f"outputs/disease_thresholds_{n}.json"))
    P = np.load(f"outputs/probs_{n}_test.npy")
    flag = (P >= np.array([th[d] for d in DISEASES])).any(1) & (P.max(1) > a["max_disease_prob"]["threshold"])
    rows.append({"model": n,
                 "IF_AUROC": a["isolation_forest"]["test_auroc"], "IF_acc": a["isolation_forest"]["test_accuracy"],
                 "MaxProb_AUROC": a["max_disease_prob"]["test_auroc"], "MaxProb_acc": a["max_disease_prob"]["test_accuracy"],
                 "normal_called_normal": round((~flag[nf]).mean(), 3), "abnormal_flagged": round(flag[~nf].mean(), 3)})
df = pd.DataFrame(rows); df.to_csv("outputs/anomaly_summary.csv", index=False); print(df.to_string(index=False))
import argparse, json, numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="densenet121")
n = ap.parse_args().model
S = ["train", "val", "test"]
F = {s: np.load(f"outputs/feats_{n}_{s}.npy") for s in S}
P = {s: np.load(f"outputs/probs_{n}_{s}.npy") for s in S}
nf = {s: pd.read_csv(f"data/splits/xray_{s}.csv")["No_Finding"].values for s in S}
iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(F["train"][nf["train"] == 1])
joblib.dump(iso, f"outputs/isolation_forest_{n}.joblib")
fns = {"isolation_forest": lambda s: -iso.score_samples(F[s]),
       "max_disease_prob": lambda s: P[s].max(1)}
res = {}
for k, fn in fns.items():
    fpr, tpr, thr = roc_curve(1 - nf["val"], fn("val"))
    t = float(thr[np.argmax(tpr - fpr)])          # Youden J on val
    sc = fn("test"); y = 1 - nf["test"]
    res[k] = {"threshold": t, "test_auroc": round(roc_auc_score(y, sc), 4),
              "test_accuracy": round(accuracy_score(y, sc > t), 4)}
    print(k, res[k])
json.dump(res, open(f"outputs/anomaly_results_{n}.json", "w"), indent=1)
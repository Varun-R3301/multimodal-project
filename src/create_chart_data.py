import json, sys, numpy as np, pandas as pd, joblib
sys.path.insert(0, "src")
from config import DISEASES
from sklearn.metrics import roc_curve, roc_auc_score
n = "densenet121"
al = pd.concat([pd.read_csv(f"data/splits/xray_{s}.csv") for s in ["train", "val", "test"]])
te = pd.read_csv("data/splits/xray_test.csv"); y = 1 - te["No_Finding"].values
P = np.load(f"outputs/probs_{n}_test.npy"); F = np.load(f"outputs/feats_{n}_test.npy")
iso = joblib.load(f"outputs/isolation_forest_{n}.joblib")
out = {"label_counts": {d: int(al[d].sum()) for d in DISEASES + ["No_Finding"]}, "scores": {}}
for k, s in {"Isolation Forest": -iso.score_samples(F), "Max disease probability": P.max(1)}.items():
    b = np.linspace(s.min(), s.max(), 21); fpr, tpr, _ = roc_curve(y, s)
    ix = np.linspace(0, len(fpr) - 1, min(150, len(fpr))).astype(int)
    out["scores"][k] = {"bins": [round(float(v), 3) for v in b[:-1]],
        "normal": np.histogram(s[y == 0], bins=b)[0].tolist(), "abnormal": np.histogram(s[y == 1], bins=b)[0].tolist(),
        "auroc": round(float(roc_auc_score(y, s)), 4), "roc": {"fpr": fpr[ix].round(4).tolist(), "tpr": tpr[ix].round(4).tolist()}}
json.dump(out, open("outputs/chart_data.json", "w")); print("saved", out["scores"]["Isolation Forest"]["auroc"], out["scores"]["Max disease probability"]["auroc"])
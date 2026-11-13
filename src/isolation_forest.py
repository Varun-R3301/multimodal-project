import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from config import *

def load(split):
    f = np.load(ROOT / f"outputs/feats_{split}.npy")
    df = pd.read_csv(SPLITS / f"xray_{split}.csv")
    return f, df["No_Finding"].values

ftr, ntr = load("train")
fva, nva = load("val")
fte, nte = load("test")

iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1)
iso.fit(ftr[ntr == 1])                       # fit on normal images only

# higher score = more abnormal
s_va, s_te = -iso.score_samples(fva), -iso.score_samples(fte)
y_va, y_te = 1 - nva, 1 - nte                # 1 = abnormal

# threshold chosen on validation (best accuracy), then applied to test
ths = np.quantile(s_va, np.linspace(0.05, 0.95, 91))
th = max(ths, key=lambda t: accuracy_score(y_va, s_va > t))
pred = (s_te > th).astype(int)

print("Val  AUROC:", round(roc_auc_score(y_va, s_va), 4))
print("Test AUROC:", round(roc_auc_score(y_te, s_te), 4))
print("Test accuracy:", round(accuracy_score(y_te, pred), 4))
print(classification_report(y_te, pred, target_names=["Normal", "Abnormal"]))
np.save(ROOT / "outputs/iso_threshold.npy", th)

import joblib
joblib.dump(iso, ROOT / "outputs/isolation_forest.joblib")
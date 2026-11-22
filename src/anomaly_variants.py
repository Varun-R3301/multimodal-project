import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

n = "densenet121"
F = {s: np.load(f"outputs/feats_{n}_{s}.npy") for s in ["train", "test"]}
nf = {s: pd.read_csv(f"data/splits/xray_{s}.csv")["No_Finding"].values for s in ["train", "test"]}
Xn = F["train"][nf["train"] == 1]; y = 1 - nf["test"]

pca = PCA(64, whiten=True, random_state=42).fit(Xn)
iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(pca.transform(Xn))
print("PCA64 + IsolationForest AUROC:", round(roc_auc_score(y, -iso.score_samples(pca.transform(F["test"]))), 4))

mu = Xn.mean(0); P = np.linalg.inv(np.cov(Xn, rowvar=False) + 1e-3 * np.eye(Xn.shape[1]))
d = F["test"] - mu
print("Mahalanobis AUROC:", round(roc_auc_score(y, np.einsum("ij,jk,ik->i", d, P, d)), 4))
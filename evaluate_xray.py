import sys, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
sys.path.insert(0, "src")
from config import DISEASES
from datasets import XrayDataset
from models import get_model

dev = "cuda"
ds = XrayDataset("test")   # adjust if your signature differs
dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
rows = {}
for name in ["resnet18", "mobilenet_v2", "densenet121"]:
    m = get_model(name).to(dev)
    sd = torch.load(f"outputs/{name}_best.pt", map_location="cpu")
    if isinstance(sd, dict) and "model" in sd: sd = sd["model"]
    m.load_state_dict(sd); m.eval()
    P, Y = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in dl:
            P.append(torch.sigmoid(m(x.to(dev)).float()).cpu().numpy()); Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    np.save(f"outputs/test_probs_{name}.npy", P)
    aucs = {d: roc_auc_score(Y[:, i], P[:, i]) for i, d in enumerate(DISEASES)}
    aucs["MEAN"] = float(np.mean(list(aucs.values())))
    rows[name] = aucs
    print(name, "test mean AUROC:", round(aucs["MEAN"], 4))
df = pd.DataFrame(rows).round(4)
df.to_csv("outputs/xray_test_results.csv")
print(df)
import argparse, numpy as np, torch
from torch.utils.data import DataLoader
from datasets import XrayDataset
from model_utils import load_model, head_of

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="densenet121")
n = ap.parse_args().model
m = load_model(n, "cuda"); store = []
head_of(m, n).register_forward_hook(lambda mod, i, o: store.append(i[0].float().cpu()))
for s in ["train", "val", "test"]:
    dl = DataLoader(XrayDataset(s), batch_size=64, shuffle=False, num_workers=0)
    store.clear(); P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _ in dl:
            P.append(torch.sigmoid(m(x.cuda()).float()).cpu().numpy())
    F = torch.cat(store).numpy(); P = np.concatenate(P)
    np.save(f"outputs/feats_{n}_{s}.npy", F); np.save(f"outputs/probs_{n}_{s}.npy", P)
    print(s, F.shape, P.shape)
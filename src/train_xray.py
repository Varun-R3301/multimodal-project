import argparse, time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from config import *
from datasets import XrayDataset
from models import get_model

dev = "cuda"

def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in loader:
            ps.append(torch.sigmoid(model(x.to(dev)).float()).cpu().numpy())
            ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {d: roc_auc_score(y[:, i], p[:, i]) for i, d in enumerate(DISEASES) if 0 < y[:, i].sum() < len(y)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--subset", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(SEED)
    (ROOT / "outputs").mkdir(exist_ok=True)

    tr, va = XrayDataset("train"), XrayDataset("val")
    pos = tr.labels.sum(0)
    pos_weight = torch.tensor(np.clip((len(tr) - pos) / np.maximum(pos, 1), 1, 20), dtype=torch.float32).to(dev)
    if a.subset:
        rng = np.random.RandomState(SEED)
        tr = Subset(tr, rng.choice(len(tr), a.subset, replace=False))
        va = Subset(va, rng.choice(len(va), min(1000, len(va)), replace=False))

    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    vl = DataLoader(va, batch_size=a.batch, num_workers=4, pin_memory=True, persistent_workers=True)

    model = get_model(a.model).to(dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tl))
    scaler = torch.amp.GradScaler("cuda")
    best = 0
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if torch.rand(1).item() < 0.5:                      # augmentation: horizontal flip
                x = torch.flip(x, dims=[3])
            x = x * (1 + 0.1 * (torch.rand(1, device=dev) - 0.5))  # brightness/contrast jitter
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        aucs = evaluate(model, vl)
        mean = float(np.mean(list(aucs.values())))
        print(f"epoch {ep+1}/{a.epochs} loss {tot/len(tl):.4f} val mean AUROC {mean:.4f} time {time.time()-t0:.0f}s")
        if mean > best:
            best = mean
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ROOT / f"outputs/{a.model}_best.pt")
    print("best val AUROC:", round(best, 4))

if __name__ == "__main__":
    main()
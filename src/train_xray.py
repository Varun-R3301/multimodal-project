import argparse
import time
import csv

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score

from .config import *
from datasets import XrayDataset
from models import get_model

dev = "cuda"
TRAIN_EVAL_N = 10000  # fixed training subset used for train metrics


def evaluate(model, loader, loss_fn):
    model.eval()
    ys, ps = [], []
    total_loss, total_samples, correct, total_labels = 0.0, 0, 0, 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(dev, non_blocking=True)
            y_dev = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x).float()
                loss = loss_fn(logits, y_dev)
            probs = torch.sigmoid(logits)
            bs = x.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            pred = (probs >= 0.5).float()
            correct += (pred.cpu() == y).sum().item()
            total_labels += y.numel()
            ps.append(probs.cpu().numpy())
            ys.append(y.numpy())

    y_true, y_prob = np.concatenate(ys), np.concatenate(ps)
    aucs = {}
    for i, d in enumerate(DISEASES):
        if 0 < y_true[:, i].sum() < len(y_true):
            aucs[d] = roc_auc_score(y_true[:, i], y_prob[:, i])

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": correct / max(total_labels, 1),
        "aucs": aucs,
        "mean_auc": float(np.mean(list(aucs.values()))) if aucs else 0.0,
    }


def save_history(history, name):
    d = ROOT / "outputs" / "training_history"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}_history.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    print(f"Training history saved: {p}")


def generate_graphs(history, name):
    gd = ROOT / "outputs" / "graphs"
    gd.mkdir(parents=True, exist_ok=True)
    ep = [r["epoch"] for r in history]
    tr_loss = [r["train_loss"] for r in history]
    va_loss = [r["val_loss"] for r in history]
    tr_acc = [r["train_accuracy"] * 100 for r in history]
    va_acc = [r["val_accuracy"] * 100 for r in history]
    tr_auc = [r["train_mean_auroc"] for r in history]
    va_auc = [r["val_mean_auroc"] for r in history]
    best_ep = int(np.argmax(va_auc)) + 1

    def one(title, ylabel, series, fname):
        plt.figure(figsize=(9, 5))
        for vals, lab in series:
            plt.plot(ep, vals, marker="o", label=lab)
        plt.axvline(best_ep, color="gray", ls="--", alpha=.6, label=f"Best val AUROC (epoch {best_ep})")
        plt.title(f"{name} - {title}")
        plt.xlabel("Epoch"); plt.ylabel(ylabel)
        plt.xticks(ep); plt.grid(True, alpha=.3); plt.legend()
        plt.tight_layout()
        plt.savefig(gd / fname, dpi=300)
        plt.close()

    one("Training vs Validation Loss", "Weighted BCE loss",
        [(tr_loss, "Training loss"), (va_loss, "Validation loss")], f"{name}_loss.png")
    one("Training vs Validation AUROC", "Mean AUROC (14 diseases)",
        [(tr_auc, "Training AUROC (10k subset)"), (va_auc, "Validation AUROC")], f"{name}_auroc.png")
    one("Per-label accuracy at 0.5 cutoff", "Accuracy (%)",
        [(tr_acc, "Training (10k subset)"), (va_acc, "Validation")], f"{name}_accuracy.png")

    # combined summary figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].plot(ep, tr_loss, marker="o", label="Train"); ax[0].plot(ep, va_loss, marker="o", label="Validation")
    ax[0].set_title("Loss"); ax[0].set_ylabel("Weighted BCE")
    ax[1].plot(ep, tr_auc, marker="o", label="Train (10k subset)"); ax[1].plot(ep, va_auc, marker="o", label="Validation")
    ax[1].set_title("Mean AUROC"); ax[1].set_ylabel("AUROC")
    ax[2].plot(ep, tr_acc, marker="o", label="Train (10k subset)"); ax[2].plot(ep, va_acc, marker="o", label="Validation")
    ax[2].set_title("Per-label accuracy @0.5"); ax[2].set_ylabel("%")
    for a in ax:
        a.set_xlabel("Epoch"); a.set_xticks(ep); a.grid(True, alpha=.3); a.legend()
    fig.suptitle(f"{name} - training summary (single seed)")
    plt.tight_layout()
    plt.savefig(gd / f"{name}_summary.png", dpi=300)
    plt.close()

    # per-disease validation AUROC
    plt.figure(figsize=(12, 7))
    for d in DISEASES:
        vals = [r[f"val_auc_{d}"] if r[f"val_auc_{d}"] != "" else np.nan for r in history]
        if not np.all(np.isnan(vals)):
            plt.plot(ep, vals, marker="o", label=d)
    plt.title(f"{name} - Disease-wise Validation AUROC")
    plt.xlabel("Epoch"); plt.ylabel("AUROC"); plt.xticks(ep); plt.grid(True, alpha=.3)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(gd / f"{name}_disease_auroc.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Graphs saved in: {gd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _curves (protects your real checkpoint)")
    a = ap.parse_args()
    name = a.model + a.tag

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    (ROOT / "outputs").mkdir(exist_ok=True)

    print("\nLoading datasets...")
    tr, va = XrayDataset("train"), XrayDataset("val")
    pos = tr.labels.sum(0)
    pos_weight = torch.tensor(
        np.clip((len(tr) - pos) / np.maximum(pos, 1), 1, 20), dtype=torch.float32
    ).to(dev)

    if a.subset:
        rng = np.random.RandomState(SEED)
        tr = Subset(tr, rng.choice(len(tr), a.subset, replace=False))
        va = Subset(va, rng.choice(len(va), min(1000, len(va)), replace=False))

    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=4,
                    pin_memory=True, persistent_workers=True)
    vl = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=4,
                    pin_memory=True, persistent_workers=True)

    # fixed training subset for train metrics (saves a full pass every epoch)
    ev_idx = np.random.RandomState(SEED).choice(len(tr), min(TRAIN_EVAL_N, len(tr)), replace=False)
    tel = DataLoader(Subset(tr, ev_idx), batch_size=a.batch, shuffle=False,
                     num_workers=4, pin_memory=True)

    print(f"\nLoading model: {a.model}")
    model = get_model(a.model).to(dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tl))
    scaler = torch.amp.GradScaler("cuda")

    best, history = 0.0, []
    print("\nStarting training...\n")

    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        tot_loss, tot_n = 0.0, 0

        for x, y in tl:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
            x = x * (1 + 0.1 * (torch.rand(1, device=dev) - 0.5))

            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            tot_loss += loss.item() * x.size(0)
            tot_n += x.size(0)

        train_m = evaluate(model, tel, loss_fn)
        val_m = evaluate(model, vl, loss_fn)
        train_loss = tot_loss / max(tot_n, 1)

        row = {
            "epoch": ep + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_m["loss"], 6),
            "train_accuracy": round(train_m["accuracy"], 6),
            "val_accuracy": round(val_m["accuracy"], 6),
            "train_mean_auroc": round(train_m["mean_auc"], 6),
            "val_mean_auroc": round(val_m["mean_auc"], 6),
        }
        for d in DISEASES:
            row[f"val_auc_{d}"] = round(val_m["aucs"][d], 6) if d in val_m["aucs"] else ""
        history.append(row)

        print("=" * 55)
        print(f"Epoch {ep + 1}/{a.epochs}")
        print(f"Train loss {train_loss:.4f} | Val loss {val_m['loss']:.4f}")
        print(f"Train AUROC {train_m['mean_auc']:.4f} | Val AUROC {val_m['mean_auc']:.4f}")
        print(f"Per-label acc @0.5: train {train_m['accuracy']*100:.2f}% | val {val_m['accuracy']*100:.2f}%")
        print(f"Time {time.time() - t0:.0f} s")

        if val_m["mean_auc"] > best:
            best = val_m["mean_auc"]
            torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                       ROOT / f"outputs/{name}_best.pt")
            print("Best checkpoint updated")

        # save after every epoch so a crash does not lose the curves
        save_history(history, name)

    print(f"\nTraining completed. Best validation AUROC: {best:.4f}")
    generate_graphs(history, name)


if __name__ == "__main__":
    main()
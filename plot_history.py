import argparse, csv, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
HIST = ROOT / "outputs" / "training_history"
OUT = ROOT / "outputs" / "graphs"
NAMES = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2", "densenet121": "DenseNet-121"}


def load_csv(p):
    rows = []
    for r in csv.DictReader(open(p)):
        rows.append({k: (float(v) if v not in ("", None) else float("nan")) for k, v in r.items()})
    return rows


def read_text(p):  # PowerShell '>' redirect writes UTF-16
    b = Path(p).read_bytes()
    return b.decode("utf-16" if b[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="ignore")


def parse_log(p):
    t = read_text(p)
    pat = {
        "epoch": r"Epoch (\d+)/\d+",
        "train_loss": r"Training Loss\s*:\s*([\d.]+)",
        "val_loss": r"Validation Loss\s*:\s*([\d.]+)",
        "train_accuracy": r"Training Accuracy\s*:\s*([\d.]+)%",
        "val_accuracy": r"Validation Accuracy\s*:\s*([\d.]+)%",
        "val_mean_auroc": r"Validation AUROC\s*:\s*([\d.]+)",
    }
    cols = {k: [float(x) for x in re.findall(v, t)] for k, v in pat.items()}
    n = {len(v) for v in cols.values()}
    if len(n) != 1 or 0 in n:
        raise SystemExit(f"Log not parseable, counts per field: { {k: len(v) for k, v in cols.items()} }")
    rows = []
    for i in range(n.pop()):
        r = {k: cols[k][i] for k in cols}
        r["train_accuracy"] /= 100
        r["val_accuracy"] /= 100
        rows.append(r)
    return rows


def plot_model(rows, key):
    name = NAMES.get(key, key)
    ep = [r["epoch"] for r in rows]
    OUT.mkdir(parents=True, exist_ok=True)

    def save(fig, suffix):
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_{suffix}.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    # per-label accuracy at 0.5 threshold (inflated: most labels are negative)
    f, a = plt.subplots(figsize=(8, 4.5))
    a.plot(ep, [r["train_accuracy"] * 100 for r in rows], "o-", label="Training")
    a.plot(ep, [r["val_accuracy"] * 100 for r in rows], "o-", label="Validation")
    a.set(title=f"{name}: per-label accuracy (threshold 0.5)", xlabel="Epoch", ylabel="Accuracy (%)")
    a.set_xticks(ep); a.grid(alpha=.3); a.legend()
    save(f, "accuracy")

    f, a = plt.subplots(figsize=(8, 4.5))
    a.plot(ep, [r["train_loss"] for r in rows], "o-", label="Training")
    a.plot(ep, [r["val_loss"] for r in rows], "o-", label="Validation")
    a.set(title=f"{name}: loss (weighted BCE)", xlabel="Epoch", ylabel="Loss")
    a.set_xticks(ep); a.grid(alpha=.3); a.legend()
    save(f, "loss")

    f, a = plt.subplots(figsize=(8, 4.5))
    au = [r["val_mean_auroc"] for r in rows]
    a.plot(ep, au, "o-", color="#0e7c86", label="Mean validation AUROC")
    b = max(range(len(au)), key=au.__getitem__)
    a.annotate(f"best {au[b]:.4f} (epoch {int(ep[b])})", (ep[b], au[b]),
               textcoords="offset points", xytext=(0, 10), ha="center")
    a.set(title=f"{name}: validation AUROC", xlabel="Epoch", ylabel="Mean AUROC (14 diseases)")
    a.set_xticks(ep); a.grid(alpha=.3); a.legend(loc="lower right")
    save(f, "auroc")

    dk = [k for k in rows[0] if k.startswith("val_auc_")]
    if dk:
        f, a = plt.subplots(figsize=(11, 6))
        for k in dk:
            a.plot(ep, [r[k] for r in rows], "o-", ms=3, label=k[8:])
        a.set(title=f"{name}: per-disease validation AUROC", xlabel="Epoch", ylabel="AUROC")
        a.set_xticks(ep); a.grid(alpha=.3)
        a.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        save(f, "disease_auroc")
    print("graphs saved for", name)


def plot_compare(all_rows):
    if len(all_rows) < 2:
        return
    f, a = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, rows in all_rows.items():
        ep = [r["epoch"] for r in rows]
        a[0].plot(ep, [r["val_mean_auroc"] for r in rows], "o-", label=NAMES.get(k, k))
        a[1].plot(ep, [r["val_loss"] for r in rows], "o-", label=NAMES.get(k, k))
    a[0].set(title="Validation AUROC by epoch", xlabel="Epoch", ylabel="Mean AUROC")
    a[1].set(title="Validation loss by epoch", xlabel="Epoch", ylabel="Loss")
    for x in a:
        x.grid(alpha=.3); x.legend()
    f.tight_layout()
    f.savefig(OUT / "compare_models_val.png", dpi=250)
    plt.close(f)
    print("saved compare_models_val.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="saved console log of a training run")
    ap.add_argument("--model", help="model key for --log, e.g. densenet121")
    a = ap.parse_args()

    data = {}
    if a.log:
        if not a.model:
            raise SystemExit("--model is required with --log")
        data[a.model] = parse_log(a.log)
    else:
        for p in sorted(HIST.glob("*_history.csv")):
            data[p.name.replace("_history.csv", "")] = load_csv(p)
    if not data:
        raise SystemExit("No history found. Use --log <file> --model <name>.")
    for k, rows in data.items():
        plot_model(rows, k)
    plot_compare(data)
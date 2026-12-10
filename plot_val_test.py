import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, os

models = ["ResNet-18", "MobileNetV2", "DenseNet-121"]
val  = [0.8223, 0.8302, 0.8410]   # from your validation runs
test = [0.8177, 0.8285, 0.8339]   # from evaluate_xray.py

x = np.arange(3); w = 0.35
fig, ax = plt.subplots(figsize=(7, 4.5))
b1 = ax.bar(x - w/2, val,  w, label="Validation (22 checkpoint selection)".replace("22 ", ""), color="#7e97aa")
b2 = ax.bar(x + w/2, test, w, label="Test (22,294 images)", color="#0e7c86")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.002, f"{b.get_height():.4f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(models)
ax.set_ylim(0.78, 0.86); ax.set_ylabel("Mean AUROC (14 diseases)")
ax.set_title("Validation vs test AUROC (single seed)")
ax.legend(loc="lower right"); ax.grid(axis="y", alpha=.3)
os.makedirs("outputs/figures", exist_ok=True)
plt.tight_layout(); plt.savefig("outputs/figures/val_vs_test_auroc.png", dpi=200)
print("saved outputs/figures/val_vs_test_auroc.png")
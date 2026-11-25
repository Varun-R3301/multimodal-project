import sys, os, time, torch, pandas as pd
sys.path.insert(0, "src")
from model_utils import load_model
res = pd.read_csv("outputs/xray_test_results.csv", index_col=0)
an = pd.read_csv("outputs/anomaly_summary.csv").set_index("model")
x = torch.randn(1, 3, 224, 224); rows = []
for n in ["resnet18", "mobilenet_v2", "densenet121"]:
    m = load_model(n, "cpu")
    with torch.no_grad():
        for _ in range(3): m(x)
        t = time.perf_counter()
        for _ in range(20): m(x)
        ms = (time.perf_counter() - t) / 20 * 1000
    rows.append({"model": n, "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                 "file_MB": round(os.path.getsize(f"outputs/{n}_best.pt") / 1e6, 1), "cpu_ms_per_image": round(ms),
                 "mean_auroc": res.loc["MEAN", n], "iso_auroc": an.loc[n, "IF_AUROC"],
                 "maxprob_auroc": an.loc[n, "MaxProb_AUROC"], "normal_called_normal": an.loc[n, "normal_called_normal"],
                 "abnormal_flagged": an.loc[n, "abnormal_flagged"]})
df = pd.DataFrame(rows); df.to_csv("outputs/model_matrix.csv", index=False); print(df.to_string(index=False))
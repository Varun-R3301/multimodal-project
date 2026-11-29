import sys, re, json, shutil, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "src")
from config import DISEASES

out = Path("demo_samples"); (out / "xray/normal").mkdir(parents=True, exist_ok=True); (out / "xray/abnormal").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42); N = "densenet121"

# ---------- X-ray: samples the main model handles clearly ----------
df = pd.read_csv("data/splits/xray_test.csv")
pc = next(c for c in df.columns if df[c].astype(str).str.lower().str.endswith((".png", ".jpg")).mean() > .9)
P = np.load(f"outputs/probs_{N}_test.npy"); assert len(P) == len(df), "probs and split CSV differ in length"
thr = json.load(open(f"outputs/disease_thresholds_{N}.json")); T = np.array([thr[d] for d in DISEASES])
gt = json.load(open(f"outputs/anomaly_results_{N}.json"))["max_disease_prob"]["threshold"]
flag = (P >= T).any(1) & (P.max(1) > gt)
Y = df[DISEASES].values; nf = df["No_Finding"].values == 1; top = P.argmax(1)
good_norm = np.where(nf & ~flag)[0]
good_abn = np.where((Y.sum(1) == 1) & flag & (Y[np.arange(len(df)), top] == 1))[0]

def find(p):
    for c in (Path(p), Path("data/processed/xray") / Path(p).name):
        if c.exists(): return c
    return None

rows = []
def take(idx, folder, label):
    s = find(df[pc].iloc[idx])
    if s is None: return
    shutil.copy(s, out / "xray" / folder / s.name)
    rows.append({"file": f"xray/{folder}/{s.name}", "true_label": label, "model_top": DISEASES[top[idx]], "top_prob": round(float(P[idx].max()), 3)})

for i in rng.choice(good_norm, min(10, len(good_norm)), replace=False): take(i, "normal", "No_Finding")
for d_i, d in enumerate(DISEASES):
    c = [i for i in good_abn if Y[i, d_i] == 1]
    for i in rng.choice(c, min(2, len(c)), replace=False) if c else []: take(i, "abnormal", d)
pd.DataFrame(rows).to_csv(out / "xray_manifest.csv", index=False); print("X-ray samples copied:", len(rows))

# ---------- Audio: original WAVs from the test patients ----------
try:
    (out / "audio").mkdir(exist_ok=True); a = pd.read_csv("data/splits/audio_test.csv")
    fc = next(c for c in a.columns if a[c].astype(str).str.match(r"^\d{3}_").mean() > .9)
    dc = next((c for c in a.columns if "diag" in c.lower()), None)
    a["rec"] = a[fc].astype(str).map(lambda s: "_".join(Path(s).stem.split("_")[:5]))
    src = Path("data/raw/audio/audio_and_txt_files"); n = 0
    for dg, g in (a.groupby(dc) if dc else [("all", a)]):
        for r in rng.permutation(g["rec"].unique())[:2]:
            if (src / f"{r}.wav").exists():
                shutil.copy(src / f"{r}.wav", out / "audio" / f"{dg}_{r}.wav"); n += 1
    print("Audio samples copied:", n)
except Exception as e:
    print("Audio step skipped:", e, "\nColumns:", list(a.columns) if "a" in dir() else "?")
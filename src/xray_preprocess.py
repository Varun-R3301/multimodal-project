import cv2
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit
from config import *

def main():
    PROC_XRAY.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_XRAY / "Data_Entry_2017_v2020.csv")
    files = {p.name: p for p in RAW_XRAY.rglob("*.png")}
    df = df[df["Image Index"].isin(files)].reset_index(drop=True)
    print("Images matched to CSV:", len(df))

    for d in DISEASES:
        df[d] = df["Finding Labels"].apply(lambda s: int(d in s.split("|")))
    df["No_Finding"] = (df[DISEASES].sum(axis=1) == 0).astype(int)

    # patient-level split: 70 / 10 / 20
    g = df["Patient ID"]
    tv_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=g))
    tv = df.iloc[tv_idx]
    tr_i, va_i = next(GroupShuffleSplit(1, test_size=0.125, random_state=SEED).split(tv, groups=tv["Patient ID"]))
    df["split"] = ""
    df.loc[tv.index[tr_i], "split"] = "train"
    df.loc[tv.index[va_i], "split"] = "val"
    df.loc[df.index[test_idx], "split"] = "test"

    # resize to 224x224 grayscale PNG
    ok = []
    for name in tqdm(df["Image Index"], desc="Resizing"):
        out = PROC_XRAY / name
        if not out.exists():
            img = cv2.imread(str(files[name]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                ok.append(False)
                continue
            cv2.imwrite(str(out), cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
        ok.append(True)
    df = df[ok].copy()

    df["path"] = df["Image Index"].apply(lambda n: f"data/processed/xray/{n}")
    cols = ["Image Index", "path", "Patient ID", "Finding Labels", "No_Finding"] + DISEASES
    for s in ["train", "val", "test"]:
        df[df["split"] == s][cols].to_csv(SPLITS / f"xray_{s}.csv", index=False)
        print(s, (df["split"] == s).sum())
    print(df[DISEASES + ["No_Finding"]].sum())

if __name__ == "__main__":
    main()
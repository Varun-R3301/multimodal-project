import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit
from config import *

AUDIO_DIR = RAW_AUDIO / "audio_and_txt_files"

def main():
    PROC_AUDIO.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)

    diag = pd.read_csv(RAW_AUDIO / "patient_diagnosis.csv", header=None, names=["patient", "diagnosis"])
    diag_map = dict(zip(diag["patient"], diag["diagnosis"]))
    n_samples = SR * AUDIO_SEC

    rows = []
    wavs = sorted(AUDIO_DIR.glob("*.wav"))
    print("WAV files:", len(wavs))
    for wav in tqdm(wavs, desc="Audio"):
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            continue
        patient = int(wav.stem.split("_")[0])
        if patient not in diag_map:
            continue
        y, _ = librosa.load(wav, sr=SR, mono=True)
        with open(txt) as f:
            for i, line in enumerate(f):
                parts = line.split()
                if len(parts) != 4:
                    continue
                s, e, crackle, wheeze = float(parts[0]), float(parts[1]), int(parts[2]), int(parts[3])
                seg = y[int(s * SR):int(e * SR)]
                if len(seg) < int(0.2 * SR):
                    continue
                seg = seg[:n_samples]
                seg = np.pad(seg, (0, n_samples - len(seg)))
                mel = librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=1024, hop_length=512, n_mels=N_MELS)
                logmel = librosa.power_to_db(mel + 1e-10, top_db=80).astype(np.float32)
                name = f"{wav.stem}_c{i}.npy"
                np.save(PROC_AUDIO / name, logmel)
                rows.append({"file": name, "path": f"data/processed/audio/{name}", "patient": patient,
                             "diagnosis": diag_map[patient], "crackle": crackle, "wheeze": wheeze})

    df = pd.DataFrame(rows)
    print("Cycles:", len(df), "| shape example:", np.load(ROOT / df.path[0]).shape)

    # patient-level split: 70 / 10 / 20
    tv_idx, te_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=df["patient"]))
    tv = df.iloc[tv_idx]
    tr_i, va_i = next(GroupShuffleSplit(1, test_size=0.125, random_state=SEED).split(tv, groups=tv["patient"]))
    df["split"] = ""
    df.loc[tv.index[tr_i], "split"] = "train"
    df.loc[tv.index[va_i], "split"] = "val"
    df.loc[df.index[te_idx], "split"] = "test"

    for s in ["train", "val", "test"]:
        df[df["split"] == s].drop(columns="split").to_csv(SPLITS / f"audio_{s}.csv", index=False)
    print(pd.crosstab(df["diagnosis"], df["split"]))

if __name__ == "__main__":
    main()
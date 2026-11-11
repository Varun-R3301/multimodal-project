import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, classification_report
from config import *
from datasets import AudioDataset, AUDIO_MAP

class AudioCNN(nn.Module):
    def __init__(self, n_out=4):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, n_out)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))

def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for m, y, _ in loader:
            ps.append(model(m).argmax(1).numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)

def main():
    torch.manual_seed(SEED)
    tr, va, te = AudioDataset("train"), AudioDataset("val"), AudioDataset("test")
    labels = np.array([tr.cmap[AUDIO_MAP[d]] for d in tr.df.diagnosis])
    counts = np.bincount(labels, minlength=4)
    w = torch.tensor(len(labels) / (4 * np.maximum(counts, 1)), dtype=torch.float32)
    print("train class counts:", dict(zip(tr.classes, counts)))

    tl = DataLoader(tr, batch_size=64, shuffle=True)
    vl = DataLoader(va, batch_size=64)
    tel = DataLoader(te, batch_size=64)

    model = AudioCNN()
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    best = 0
    for ep in range(15):
        model.train()
        tot = 0
        for m, y, _ in tl:
            opt.zero_grad()
            loss = loss_fn(model(m), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        y, p = evaluate(model, vl)
        f1 = f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0)
        print(f"epoch {ep+1}/15 loss {tot/len(tl):.4f} val macro-F1 {f1:.4f}")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), ROOT / "outputs/audio_cnn_best.pt")

    model.load_state_dict(torch.load(ROOT / "outputs/audio_cnn_best.pt"))
    y, p = evaluate(model, tel)
    print("best val macro-F1:", round(best, 4))
    print(classification_report(y, p, labels=[0, 1, 2, 3], target_names=tr.classes, zero_division=0))

if __name__ == "__main__":
    main()
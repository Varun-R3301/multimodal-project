from torch.utils.data import DataLoader
from datasets import XrayDataset, AudioDataset

for s in ["train", "val", "test"]:
    x, a = XrayDataset(s), AudioDataset(s)
    print(f"{s}: xray={len(x)}  audio={len(a)}")

xb, yb = next(iter(DataLoader(XrayDataset("train"), batch_size=8, shuffle=True)))
print("X-ray batch:", xb.shape, yb.shape)

mb, lb, eb = next(iter(DataLoader(AudioDataset("train"), batch_size=8, shuffle=True)))
print("Audio batch:", mb.shape, lb.shape, eb.shape)
print("Audio classes:", AudioDataset("train").classes)
print("ALL OK")
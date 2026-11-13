import numpy as np
import torch
from torch.utils.data import DataLoader
from config import *
from datasets import XrayDataset
from models import get_model

def main():
    model = get_model("resnet18")
    model.load_state_dict(torch.load(ROOT / "outputs/resnet18_best.pt"))
    model.fc = torch.nn.Identity()          # output the 512-d features instead of disease scores
    model.eval()
    for split in ["train", "val", "test"]:
        ds = XrayDataset(split)
        feats = []
        with torch.no_grad():
            for x, _ in DataLoader(ds, batch_size=64, num_workers=2):
                feats.append(model(x).numpy())
        feats = np.concatenate(feats)
        np.save(ROOT / f"outputs/feats_{split}.npy", feats)
        print(split, feats.shape)

if __name__ == "__main__":
    main()
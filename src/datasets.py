import numpy as np
import pandas as pd
import torch
import cv2
from torch.utils.data import Dataset
from config import *

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

#audio label merge part below
AUDIO_CLASSES = ["Bronchiectasis", "COPD", "Healthy", "Other_Respiratory_Infection"]
AUDIO_MAP = {
    "Bronchiectasis": "Bronchiectasis", "COPD": "COPD", "Healthy": "Healthy",
    "URTI": "Other_Respiratory_Infection", "LRTI": "Other_Respiratory_Infection",
    "Bronchiolitis": "Other_Respiratory_Infection", "Pneumonia": "Other_Respiratory_Infection",
    "Asthma": "Other_Respiratory_Infection",
}
class XrayDataset(Dataset):
    def __init__(self, split):
        self.df = pd.read_csv(SPLITS / f"xray_{split}.csv")
        self.labels = self.df[DISEASES].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = cv2.imread(str(ROOT / self.df.path[i]), cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0
        img = np.stack([img] * 3, axis=-1)          # 3 channels for pretrained CNNs
        img = (img - MEAN) / STD
        img = torch.from_numpy(img).permute(2, 0, 1)
        return img, torch.from_numpy(self.labels[i])

class AudioDataset(Dataset):
    def __init__(self, split):
        self.df = pd.read_csv(SPLITS / f"audio_{split}.csv")
        self.classes = AUDIO_CLASSES #audio label merge part 
        self.cmap = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        m = np.load(ROOT / self.df.path[i])
        m = (m + 40.0) / 40.0                        # rough scaling to ~[-1, 1]
        m = torch.from_numpy(m).unsqueeze(0)         # (1, 64, 157)
        y = self.cmap[AUDIO_MAP[self.df.diagnosis[i]]]  # this also audio label merge part 
        extra = torch.tensor([self.df.crackle[i], self.df.wheeze[i]], dtype=torch.float32)
        return m, y, extra
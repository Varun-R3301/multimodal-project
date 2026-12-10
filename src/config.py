from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_XRAY = ROOT / "data/raw/xray"
RAW_AUDIO = ROOT / "data/raw/audio"
PROC_XRAY = ROOT / "data/processed/xray"
PROC_AUDIO = ROOT / "data/processed/audio"
SPLITS = ROOT / "data/splits"

SEED = 42
IMG_SIZE = 224

DISEASES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia", 
]

# audio (used in the next step)
SR = 16000
AUDIO_SEC = 5
N_MELS = 64
from pathlib import Path

dirs = [
    "data/raw/xray", "data/raw/audio",
    "data/processed/xray", "data/processed/audio",
    "data/splits", "src", "outputs",
]
for d in dirs:
    Path(d).mkdir(parents=True, exist_ok=True)
for f in ["config", "xray_preprocess", "audio_preprocess", "make_splits", "datasets", "verify"]:
    Path(f"src/{f}.py").touch()
print("Folders created.")
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2, joblib, librosa, numpy as np, torch
import streamlit as st
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from config import DISEASES, SR, AUDIO_SEC, N_MELS
from datasets import MEAN, STD, AUDIO_CLASSES
from models import get_model
from train_audio import AudioCNN

dev = "cuda" if torch.cuda.is_available() else "cpu"
PAIRS = {"Pneumonia": "Other_Respiratory_Infection", "Emphysema": "COPD"}

@st.cache_resource
def load_all():
    cnn = get_model("resnet18")
    cnn.load_state_dict(torch.load(ROOT / "outputs/resnet18_best.pt", map_location="cpu"))
    cnn.to(dev).eval()
    body = get_model("resnet18")
    body.load_state_dict(torch.load(ROOT / "outputs/resnet18_best.pt", map_location="cpu"))
    body.fc = torch.nn.Identity()
    body.to(dev).eval()
    acnn = AudioCNN()
    acnn.load_state_dict(torch.load(ROOT / "outputs/audio_cnn_best.pt", map_location="cpu"))
    acnn.to(dev).eval()
    iso = joblib.load(ROOT / "outputs/isolation_forest.joblib")
    th = float(np.load(ROOT / "outputs/iso_threshold.npy"))
    return cnn, body, acnn, iso, th

def prep_xray(file_bytes):
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    rgb = np.stack([img] * 3, axis=-1)
    x = torch.from_numpy(((rgb - MEAN) / STD).astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    return x, rgb

def prep_audio(file):
    y, _ = librosa.load(file, sr=SR, mono=True)
    n = SR * AUDIO_SEC
    wins = [y[i:i + n] for i in range(0, max(len(y) - n // 2, 1), n)][:6]
    mels = []
    for w in wins:
        w = np.pad(w, (0, n - len(w)))
        m = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=1024, hop_length=512, n_mels=N_MELS)
        m = librosa.power_to_db(m + 1e-10, top_db=80).astype(np.float32)
        mels.append((m + 40.0) / 40.0)
    return torch.from_numpy(np.stack(mels)).unsqueeze(1)

st.set_page_config(page_title="Multimodal Lung Screening", layout="wide")
st.title("Multimodal Respiratory Screening")
st.caption("Chest X-ray (ResNet-18 + Isolation Forest + Grad-CAM) and lung sound (CNN), fused at decision level. "
           "Academic prototype, not a medical device.")

cnn, body, acnn, iso, th = load_all()
c1, c2 = st.columns(2)
xf = c1.file_uploader("Chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
af = c2.file_uploader("Lung sound (WAV, optional)", type=["wav"])

if xf:
    x, rgb = prep_xray(xf.read())
    xd = x.to(dev)
    with torch.no_grad():
        xprob = torch.sigmoid(cnn(xd))[0].cpu().numpy()
        feat = body(xd).cpu().numpy()
    anomaly = float(-iso.score_samples(feat)[0])
    abnormal = anomaly > th

    aud = None
    if af:
        with torch.no_grad():
            aud_p = torch.softmax(acnn(prep_audio(af).to(dev)), dim=1).mean(0).cpu().numpy()
        aud = dict(zip(AUDIO_CLASSES, aud_p))

    fused = {}
    for i, d in enumerate(DISEASES):
        p = float(xprob[i])
        if aud and d in PAIRS:
            p = (p + float(aud[PAIRS[d]])) / 2
        fused[d] = p
    ranked = sorted(fused.items(), key=lambda t: -t[1])

    st.subheader("Result")
    a_healthy = (aud is None) or max(aud, key=aud.get) == "Healthy"
    if not abnormal and ranked[0][1] < 0.5 and a_healthy:
        st.success("No significant abnormality detected.")
    else:
        st.warning(f"Possible findings: {', '.join(f'{d} ({p:.2f})' for d, p in ranked[:3])}")
    st.write(f"Isolation Forest anomaly score: **{anomaly:.3f}** (threshold {th:.3f}) → "
             f"**{'abnormal' if abnormal else 'normal'}**")

    left, right = st.columns(2)
    target = left.selectbox("Grad-CAM for disease", DISEASES, index=DISEASES.index(ranked[0][0]))
    cam = GradCAM(model=cnn, target_layers=[cnn.layer4[-1]])
    heat = cam(input_tensor=xd, targets=[ClassifierOutputTarget(DISEASES.index(target))])[0]
    left.image(show_cam_on_image(rgb, heat, use_rgb=True), caption=f"Grad-CAM: {target}")
    right.image(rgb, caption="Input X-ray (224×224)")

    st.subheader("Disease probabilities")
    st.bar_chart({d: p for d, p in fused.items()})
    if aud:
        st.subheader("Audio class probabilities")
        st.bar_chart(aud)
else:
    st.info("Upload a chest X-ray to begin. Audio is optional.")
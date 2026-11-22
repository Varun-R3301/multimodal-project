import sys, os, json, numpy as np, pandas as pd, torch, cv2, joblib, librosa, altair as alt
import streamlit as st
sys.path.insert(0, "src")
from config import DISEASES, SR, AUDIO_SEC, N_MELS
from datasets import AUDIO_CLASSES
from train_audio import AudioCNN
from model_utils import load_model, head_of, gradcam

st.set_page_config(page_title="Respiratory Screening", layout="wide")
dev = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"DenseNet-121": "densenet121", "MobileNetV2": "mobilenet_v2", "ResNet-18": "resnet18"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32); STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

@st.cache_resource
def get_model(name):
    m = load_model(name, dev); store = []
    head_of(m, name).register_forward_hook(lambda mod, i, o: store.append(i[0].detach().float().cpu().numpy()))
    return m, store

@st.cache_resource
def get_iso(name):
    p, j = f"outputs/isolation_forest_{name}.joblib", f"outputs/anomaly_results_{name}.json"
    return (joblib.load(p), json.load(open(j))) if os.path.exists(p) and os.path.exists(j) else (None, None)

@st.cache_resource
def get_thr(name):
    f = f"outputs/disease_thresholds_{name}.json"
    return json.load(open(f)) if os.path.exists(f) else None

@st.cache_resource
def get_audio_model():
    m = AudioCNN(); m.load_state_dict(torch.load("outputs/audio_cnn_best.pt", map_location="cpu"))
    return m.to(dev).eval()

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
def prep(file):
    g = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rgb = np.stack([g] * 3, -1)
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).float().unsqueeze(0)
    return x.to(dev), rgb

def xray_tab(label):
    name = MODELS[label]
    f = st.file_uploader("Chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if not f: return
    x, rgb = prep(f); m, store = get_model(name); store.clear()
    with torch.no_grad():
        p = torch.sigmoid(m(x)).float().cpu().numpy()[0]
    feat = store[-1]; order = np.argsort(-p)
    st.subheader("Result")
    thr = get_thr(name); iso, res = get_iso(name)
    gate = True if res is None else p.max() > res["max_disease_prob"]["threshold"]
    hits = [i for i in order if thr and p[i] >= thr[DISEASES[i]]]
    if thr is None:
        st.info(f"No thresholds for {label}. Run src/thresholds.py.")
        st.warning(", ".join(f"{DISEASES[i]} ({p[i]:.2f})" for i in order[:3]))
    elif gate and hits:
        st.warning("Possible findings: " + ", ".join(f"{DISEASES[i]} ({p[i]:.2f})" for i in hits))
    else:
        st.success("No significant abnormality detected.")
        if hits:
            st.caption("Low-confidence signals (overall score below abnormal threshold): " +
                       ", ".join(DISEASES[i] for i in hits))
    st.caption("Per-disease thresholds fixed at 90% specificity on validation data. Screening aid only, not a diagnosis.")
    if iso is not None:
        a = float(-iso.score_samples(feat)[0]); t = res["isolation_forest"]["threshold"]
        st.write(f"Isolation Forest anomaly score: **{a:.3f}** (threshold {t:.3f}) → **{'abnormal' if a > t else 'normal'}**")
        t2 = res["max_disease_prob"]["threshold"]
        st.write(f"Supervised abnormal score (max disease prob): **{p.max():.3f}** (threshold {t2:.3f}) → **{'abnormal' if p.max() > t2 else 'normal'}**")
    d = st.selectbox("Grad-CAM for disease", DISEASES, index=int(order[0]))
    c1, c2 = st.columns(2)
    c1.image(gradcam(m, name, x, DISEASES.index(d), rgb), caption=f"Grad-CAM: {d} ({label})", use_container_width=True)
    c2.image(rgb, caption="Input (224×224)", use_container_width=True)
    df = pd.DataFrame({"disease": DISEASES, "prob": p})
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("disease:N", sort=None, title=None),
        y=alt.Y("prob:Q", scale=alt.Scale(domain=[0, 1]), title="probability")), use_container_width=True)

def audio_tab():
    f = st.file_uploader("Lung sound (WAV)", type=["wav"])
    if not f: return
    with torch.no_grad():
        pr = torch.softmax(get_audio_model()(prep_audio(f).to(dev)), 1).mean(0).cpu().numpy()
    top = AUDIO_CLASSES[int(pr.argmax())]
    st.subheader("Result")
    (st.success if top == "Healthy" else st.warning)(f"Predicted class: {top} ({pr.max():.2f})")
    st.altair_chart(alt.Chart(pd.DataFrame({"class": AUDIO_CLASSES, "prob": pr})).mark_bar().encode(
        x=alt.X("class:N", sort=None, title=None),
        y=alt.Y("prob:Q", scale=alt.Scale(domain=[0, 1]))), use_container_width=True)
    st.caption("Prediction is averaged over up to six 5-second windows of the recording. "
               "Test macro-F1 is 0.56: Bronchiectasis and Other are unreliable. Independent of the X-ray module.")

def compare_tab():
    p = "outputs/xray_test_results.csv"
    if not os.path.exists(p): st.error("Run evaluate_xray.py first."); return
    df = pd.read_csv(p, index_col=0)
    st.subheader("X-ray: test-set AUROC per disease (NIH ChestX-ray14, 22,294 test images)")
    st.dataframe(df.style.highlight_max(axis=1, color="#2e5e2e").format("{:.4f}"), use_container_width=True)
    st.bar_chart(df.loc[["MEAN"]].T, y_label="mean AUROC")
    st.caption("Validation mean AUROC (used for checkpoint selection): ResNet-18 0.8223, MobileNetV2 0.8302, DenseNet-121 0.8410. Single seed, no confidence intervals.")
    for n in MODELS.values():
        j = f"outputs/anomaly_results_{n}.json"
        if os.path.exists(j): st.write(n, json.load(open(j)))
    st.subheader("Lung sound CNN (ICBHI, cycle-level test)")
    st.table(pd.DataFrame({"class": ["COPD", "Healthy", "Bronchiectasis", "Other_Resp_Infection"],
                           "F1": [0.95, 0.61, 0.38, 0.28]}))
    st.caption("Test accuracy 0.90, macro-F1 0.56. Test has only URTI in 'Other' (57 cycles); rare classes are noisy.")
    st.subheader("Limitations")
    st.markdown("- Image and audio modules are independent: no patient-paired X-ray/audio dataset exists, so no fusion.\n"
                "- ChestX-ray14 labels are text-mined and noisy; AUROC ≈ 0.83 is near published results.\n"
                "- Severe class imbalance (Hernia, Pneumonia; COPD ≈ 77% of audio).\n"
                "- Probabilities are uncalibrated (pos_weight loss). Academic prototype, not a medical device.")

st.title("Respiratory Screening")
st.caption("Chest X-ray (14-disease multi-label CNN + Grad-CAM + anomaly scoring) and lung-sound CNN, as separate modules. Academic prototype, not a medical device.")
label = st.sidebar.selectbox("X-ray model", list(MODELS), index=0)
t1, t2, t3 = st.tabs(["X-ray", "Lung Sound", "Model Comparison"])
with t1: xray_tab(label)
with t2: audio_tab()
with t3: compare_tab()
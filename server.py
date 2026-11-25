import sys, os, io, json, base64, threading, hashlib, hmac, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch, cv2, joblib, librosa
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from config import DISEASES, SR, AUDIO_SEC, N_MELS
from datasets import AUDIO_CLASSES
from train_audio import AudioCNN
from model_utils import load_model, head_of, gradcam
from report_pdf import build_report

app = FastAPI(title="Respiratory Screening API")
app.add_middleware(SessionMiddleware, secret_key=os.environ.get("APP_SECRET", "dev-only-change-me"),
                   max_age=8 * 3600, same_site="lax")

dev = "cuda" if torch.cuda.is_available() else "cpu"
MAIN = "densenet121"
MODELS = {MAIN: "DenseNet-121"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
LOCK = threading.Lock()          # hooks and Grad-CAM share state, so one request at a time
_cache, _audio = {}, {}


def _json(p):
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------- login ----------------
def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def need_login(request: Request):
    if not request.session.get("user"):
        raise HTTPException(401, "Please sign in")
    return request.session["user"]


@app.post("/api/login")
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    u = (_json("outputs/users.json") or {}).get(username)
    if not u or not hmac.compare_digest(_hash(password, u["salt"]), u["hash"]):
        time.sleep(1)
        raise HTTPException(401, "Wrong username or password")
    request.session["user"] = {"username": username, "name": u["name"]}
    return {"name": u["name"]}


@app.post("/api/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok": True}


@app.get("/api/me")
def me(user=Depends(need_login)):
    return user


# ---------------- X-ray ----------------
def bundle(name):
    if name not in _cache:
        m = load_model(name, dev)
        store = []
        head_of(m, name).register_forward_hook(lambda mod, i, o: store.append(i[0].detach().float().cpu().numpy()))
        ip = f"outputs/isolation_forest_{name}.joblib"
        _cache[name] = dict(m=m, store=store, iso=joblib.load(ip) if os.path.exists(ip) else None,
                            res=_json(f"outputs/anomaly_results_{name}.json"),
                            thr=_json(f"outputs/disease_thresholds_{name}.json"))
    return _cache[name]


def b64png(rgb_u8):
    ok, buf = cv2.imencode(".png", rgb_u8[..., ::-1])
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def run_xray(raw: bytes, model: str, disease: str = ""):
    if model not in MODELS:
        raise HTTPException(400, "Unknown model")
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise HTTPException(400, "Not a valid image file")
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rgb = np.stack([g] * 3, -1)
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).float().unsqueeze(0).to(dev)
    with LOCK:
        b = bundle(model)
        b["store"].clear()
        with torch.no_grad():
            p = torch.sigmoid(b["m"](x)).float().cpu().numpy()[0]
        feat = b["store"][-1]
        order = np.argsort(-p)
        d = disease if disease in DISEASES else DISEASES[int(order[0])]
        cam = gradcam(b["m"], model, x, DISEASES.index(d), rgb)
    thr, res, iso = b["thr"], b["res"], b["iso"]
    if thr is None:
        raise HTTPException(500, "Run src/thresholds.py first")
    mp = float(p.max())
    gate = True if res is None else mp > res["max_disease_prob"]["threshold"]
    hits = [DISEASES[i] for i in order if p[i] >= thr[DISEASES[i]]]
    anomaly = None
    if iso is not None and res is not None:
        a = float(-iso.score_samples(feat)[0])
        ti = res["isolation_forest"]["threshold"]
        tm = res["max_disease_prob"]["threshold"]
        anomaly = {"isolation_forest": {"score": a, "threshold": ti, "abnormal": a > ti},
                   "max_prob": {"score": mp, "threshold": tm, "abnormal": mp > tm}}
    return {"model": MODELS[model], "probs": {k: float(v) for k, v in zip(DISEASES, p)}, "thresholds": thr,
            "status": "findings" if (gate and hits) else "normal",
            "findings": hits if gate else [], "low_confidence": [] if gate else hits,
            "anomaly": anomaly, "gradcam_disease": d, "gradcam": b64png(cam),
            "input": b64png((rgb * 255).astype(np.uint8))}


@app.post("/api/xray")
def xray(file: UploadFile = File(...), model: str = Form(MAIN), disease: str = Form(""), user=Depends(need_login)):
    return run_xray(file.file.read(), model, disease)


# ---------------- audio ----------------
def audio_model():
    if "m" not in _audio:
        m = AudioCNN()
        m.load_state_dict(torch.load("outputs/audio_cnn_best.pt", map_location="cpu"))
        _audio["m"] = m.to(dev).eval()
    return _audio["m"]


def run_audio(raw: bytes):
    try:
        y, _ = librosa.load(io.BytesIO(raw), sr=SR, mono=True)
    except Exception:
        raise HTTPException(400, "Could not read this WAV file")
    n = SR * AUDIO_SEC
    wins = [y[i:i + n] for i in range(0, max(len(y) - n // 2, 1), n)][:6]
    mels = []
    for w in wins:
        w = np.pad(w, (0, n - len(w)))
        m = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=1024, hop_length=512, n_mels=N_MELS)
        m = librosa.power_to_db(m + 1e-10, top_db=80).astype(np.float32)
        mels.append((m + 40.0) / 40.0)
    with LOCK, torch.no_grad():
        pr = torch.softmax(audio_model()(torch.from_numpy(np.stack(mels)).unsqueeze(1).to(dev)), 1).mean(0).cpu().numpy()
    return {"probs": {c: float(v) for c, v in zip(AUDIO_CLASSES, pr)},
            "pred": AUDIO_CLASSES[int(pr.argmax())], "windows": len(wins)}


@app.post("/api/audio")
def audio(file: UploadFile = File(...), user=Depends(need_login)):
    return run_audio(file.file.read())


# ---------------- results, analytics, report ----------------
@app.get("/api/comparison")
def comparison(user=Depends(need_login)):
    out = {"audio": {"accuracy": 0.90, "macro_f1": 0.56,
                     "f1": {"COPD": 0.95, "Healthy": 0.61, "Bronchiectasis": 0.38, "Other_Respiratory_Infection": 0.28}}}
    if os.path.exists("outputs/xray_test_results.csv"):
        df = pd.read_csv("outputs/xray_test_results.csv", index_col=0)
        out["xray"] = {"models": list(df.columns), "rows": {k: df.loc[k].tolist() for k in df.index}}
    if os.path.exists("outputs/anomaly_summary.csv"):
        out["anomaly"] = pd.read_csv("outputs/anomaly_summary.csv").to_dict("records")
    return out


@app.get("/api/analytics")
def analytics(user=Depends(need_login)):
    m = "outputs/model_matrix.csv"
    return {"matrix": pd.read_csv(m).to_dict("records") if os.path.exists(m) else None,
            "charts": _json("outputs/chart_data.json")}


@app.post("/api/report")
def report(file: UploadFile = File(...), model: str = Form(MAIN), disease: str = Form(""),
           patient_id: str = Form(""), notes: str = Form(""), audio: UploadFile = File(None),
           user=Depends(need_login)):
    d = run_xray(file.file.read(), model, disease)
    a = run_audio(audio.file.read()) if audio else None
    return Response(build_report(d, a, user["name"], patient_id, notes), media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="screening_report.pdf"'})


app.mount("/", StaticFiles(directory="web", html=True), name="web")   # keep last
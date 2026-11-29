import sys, os, io, json, base64, threading, time, secrets
sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch, cv2, joblib, librosa
from datetime import datetime
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Response, Depends
from fastapi.staticfiles import StaticFiles
from config import DISEASES, SR, AUDIO_SEC, N_MELS
from datasets import AUDIO_CLASSES
from train_audio import AudioCNN
from model_utils import load_model, head_of, gradcam
from auth_db import db, check
from report_pdf import make_pdf

app = FastAPI(title="Respiratory Screening API")
dev = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"densenet121": "DenseNet-121", "mobilenet_v2": "MobileNetV2", "resnet18": "ResNet-18"}
MAIN = "densenet121"                                      # the one model used when deployed
RESEARCH = os.environ.get("RESEARCH_MODE", "0") == "1"    # 1 = model selector + compare-all (for demos to your guide)
VAL_AUROC = {"resnet18": 0.8223, "mobilenet_v2": 0.8302, "densenet121": 0.8410}
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
LOCK = threading.Lock(); _cache, _audio, _stats = {}, {}, {}
SESS, FAILS = {}, {}

def _json(p): return json.load(open(p)) if os.path.exists(p) else None
def pick(m): return m if (RESEARCH and m in MODELS) else MAIN

# ---------------- auth ----------------
class Login(BaseModel): username: str; password: str

@app.post("/api/login")
def login(b: Login, resp: Response):
    f = FAILS.get(b.username, [0, 0])
    if f[0] >= 5 and time.time() - f[1] < 300: raise HTTPException(429, "Too many failed attempts. Try again in 5 minutes.")
    u = check(b.username.strip(), b.password)
    if not u:
        FAILS[b.username] = [f[0] + 1, time.time()]; raise HTTPException(401, "Wrong username or password")
    FAILS.pop(b.username, None); sid = secrets.token_urlsafe(32)
    SESS[sid] = {"user": u["username"], "name": u["name"], "exp": time.time() + 8 * 3600}
    resp.set_cookie("sid", sid, httponly=True, samesite="strict", max_age=8 * 3600)   # add secure=True when served over HTTPS
    return {"name": u["name"]}

def me(request: Request):
    s = SESS.get(request.cookies.get("sid", ""))
    if not s or s["exp"] < time.time(): raise HTTPException(401, "Please sign in")
    return s

@app.post("/api/logout")
def logout(request: Request, resp: Response):
    SESS.pop(request.cookies.get("sid", ""), None); resp.delete_cookie("sid"); return {"ok": True}

@app.get("/api/me")
def whoami(u=Depends(me)):
    return {"name": u["name"], "user": u["user"], "research": RESEARCH, "main": MAIN, "models": MODELS if RESEARCH else {MAIN: MODELS[MAIN]}}

# ---------------- X-ray analysis ----------------
def bundle(name):
    if name not in _cache:
        m = load_model(name, dev); store = []
        head_of(m, name).register_forward_hook(lambda mod, i, o: store.append(i[0].detach().float().cpu().numpy()))
        ip = f"outputs/isolation_forest_{name}.joblib"
        _cache[name] = dict(m=m, store=store, iso=joblib.load(ip) if os.path.exists(ip) else None,
                            res=_json(f"outputs/anomaly_results_{name}.json"), thr=_json(f"outputs/disease_thresholds_{name}.json"))
    return _cache[name]

def b64png(a):
    ok, buf = cv2.imencode(".png", a[..., ::-1]); return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()

def analyze(raw, name, disease="", cam=True):
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None: raise HTTPException(400, "Not a valid image file")
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rgb = np.stack([g] * 3, -1)
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).float().unsqueeze(0).to(dev)
    with LOCK:
        b = bundle(name); b["store"].clear()
        with torch.no_grad(): p = torch.sigmoid(b["m"](x)).float().cpu().numpy()[0]
        feat = b["store"][-1]; order = np.argsort(-p)
        d = disease if disease in DISEASES else DISEASES[int(order[0])]
        cam_img = gradcam(b["m"], name, x, DISEASES.index(d), rgb) if cam else None
    thr, res, iso = b["thr"], b["res"], b["iso"]
    if thr is None: raise HTTPException(500, "Run src/thresholds.py first")
    mp = float(p.max()); gate = True if res is None else mp > res["max_disease_prob"]["threshold"]
    hits = [DISEASES[i] for i in order if p[i] >= thr[DISEASES[i]]]
    an = None
    if iso is not None and res is not None:
        a = float(-iso.score_samples(feat)[0]); ti = res["isolation_forest"]["threshold"]; tm = res["max_disease_prob"]["threshold"]
        an = {"isolation_forest": {"score": a, "threshold": ti, "abnormal": a > ti}, "max_prob": {"score": mp, "threshold": tm, "abnormal": mp > tm}}
    r = {"model": MODELS[name], "model_key": name, "probs": {k: float(v) for k, v in zip(DISEASES, p)}, "thresholds": thr,
         "status": "findings" if (gate and hits) else "normal", "findings": hits if gate else [], "low_confidence": [] if gate else hits,
         "anomaly": an, "gradcam_disease": d}
    return r, cam_img, (rgb * 255).astype(np.uint8)

@app.post("/api/xray")
def xray(file: UploadFile = File(...), model: str = Form(""), disease: str = Form(""), u=Depends(me)):
    r, cam, inp = analyze(file.file.read(), pick(model), disease)
    r["gradcam"] = b64png(cam); r["input"] = b64png(inp); return r

@app.post("/api/xray_all")
def xray_all(file: UploadFile = File(...), u=Depends(me)):
    if not RESEARCH: raise HTTPException(403, "Research mode is off")
    raw = file.file.read(); out = {}
    for n in MODELS:
        r, _, _ = analyze(raw, n, cam=False)
        out[n] = {"label": MODELS[n], "probs": r["probs"], "thresholds": r["thresholds"], "status": r["status"]}
    return out

# ---------------- reports + history ----------------
def _scan_row(sid, u):
    with db() as c: row = c.execute("select * from scans where id=? and doctor=?", (sid, u["user"])).fetchone()
    if not row: raise HTTPException(404, "Scan not found")
    return row

@app.post("/api/report")
def report(file: UploadFile = File(...), patient_ref: str = Form(""), model: str = Form(""), disease: str = Form(""), u=Depends(me)):
    raw = file.file.read(); name = pick(model)
    r, cam, inp = analyze(raw, name, disease)
    with db() as c:
        cur = c.execute("insert into scans(doctor,patient_ref,filename,model,created,status,result) values(?,?,?,?,?,?,?)",
                        (u["user"], patient_ref.strip()[:60], (file.filename or "")[:120], r["model"], datetime.now().strftime("%Y-%m-%d %H:%M"), r["status"], json.dumps(r)))
        sid = cur.lastrowid
    cv2.imwrite(f"data/history/{sid}_in.png", inp[..., ::-1]); cv2.imwrite(f"data/history/{sid}_cam.png", cam[..., ::-1])
    return {"id": sid}

@app.get("/api/scans")
def scans(u=Depends(me)):
    with db() as c: rows = c.execute("select * from scans where doctor=? order by id desc limit 500", (u["user"],)).fetchall()
    return [{"id": r["id"], "patient_ref": r["patient_ref"], "filename": r["filename"], "model": r["model"], "created": r["created"], "status": r["status"],
             "findings": json.loads(r["result"])["findings"]} for r in rows]

@app.get("/api/scans/{sid}")
def scan(sid: int, u=Depends(me)):
    row = _scan_row(sid, u); r = json.loads(row["result"])
    enc = lambda p: "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
    r.update(input=enc(f"data/history/{sid}_in.png"), gradcam=enc(f"data/history/{sid}_cam.png"), patient_ref=row["patient_ref"], created=row["created"])
    return r

@app.get("/api/scans/{sid}/report.pdf")
def pdf(sid: int, u=Depends(me)):
    row = _scan_row(sid, u)
    s = {"id": sid, "patient_ref": row["patient_ref"], "filename": row["filename"], "created": row["created"], "doctor_name": u["name"], "result": json.loads(row["result"])}
    return Response(make_pdf(s, f"data/history/{sid}_in.png", f"data/history/{sid}_cam.png"), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="report_{sid}.pdf"'})

@app.delete("/api/scans/{sid}")
def delete_scan(sid: int, u=Depends(me)):
    _scan_row(sid, u)
    with db() as c: c.execute("delete from scans where id=?", (sid,))
    for s in ("in", "cam"):
        try: os.remove(f"data/history/{sid}_{s}.png")
        except OSError: pass
    return {"ok": True}

# ---------------- audio ----------------
def audio_model():
    if "m" not in _audio:
        m = AudioCNN(); m.load_state_dict(torch.load("outputs/audio_cnn_best.pt", map_location="cpu")); _audio["m"] = m.to(dev).eval()
    return _audio["m"]

@app.post("/api/audio")
def audio(file: UploadFile = File(...), u=Depends(me)):
    try: y, _ = librosa.load(io.BytesIO(file.file.read()), sr=SR, mono=True)
    except Exception: raise HTTPException(400, "Could not read this WAV file")
    n = SR * AUDIO_SEC; mels = []
    for w in [y[i:i + n] for i in range(0, max(len(y) - n // 2, 1), n)][:6]:
        w = np.pad(w, (0, n - len(w)))
        m = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=1024, hop_length=512, n_mels=N_MELS)
        mels.append((librosa.power_to_db(m + 1e-10, top_db=80).astype(np.float32) + 40.0) / 40.0)
    with LOCK, torch.no_grad():
        pr = torch.softmax(audio_model()(torch.from_numpy(np.stack(mels)).unsqueeze(1).to(dev)), 1).mean(0).cpu().numpy()
    return {"probs": {c: float(v) for c, v in zip(AUDIO_CLASSES, pr)}, "pred": AUDIO_CLASSES[int(pr.argmax())], "windows": len(mels)}

# ---------------- analytics ----------------
@app.get("/api/comparison")
def comparison(u=Depends(me)):
    out = {"val_auroc": VAL_AUROC, "names": MODELS, "audio": {"accuracy": 0.90, "macro_f1": 0.56,
           "f1": {"COPD": 0.95, "Healthy": 0.61, "Bronchiectasis": 0.38, "Other_Respiratory_Infection": 0.28}}}
    if os.path.exists("outputs/xray_test_results.csv"):
        df = pd.read_csv("outputs/xray_test_results.csv", index_col=0)
        out["perdisease"] = {"models": list(df.columns), "rows": {k: df.loc[k].tolist() for k in df.index}}
    if os.path.exists("outputs/anomaly_summary.csv"): out["summary"] = pd.read_csv("outputs/anomaly_summary.csv").to_dict("records")
    return out

@app.get("/api/stats")
def stats(u=Depends(me)):
    if "s" not in _stats:
        df = pd.read_csv("data/splits/xray_test.csv"); P = np.load(f"outputs/probs_{MAIN}_test.npy"); mp = P.max(1)
        nf = df["No_Finding"].values == 1; bins = np.linspace(0, 1, 21)
        _stats["s"] = {"bins": bins.tolist(), "normal": np.histogram(mp[nf], bins)[0].tolist(), "abnormal": np.histogram(mp[~nf], bins)[0].tolist(),
                       "threshold": _json(f"outputs/anomaly_results_{MAIN}.json")["max_disease_prob"]["threshold"],
                       "labels": {d: int(df[d].sum()) for d in DISEASES}, "n": int(len(df)), "n_normal": int(nf.sum()), "model": MODELS[MAIN]}
    with db() as c: rows = c.execute("select status,count(*) n from scans where doctor=? group by status", (u["user"],)).fetchall()
    return {**_stats["s"], "mine": {r["status"]: r["n"] for r in rows}}

app.mount("/", StaticFiles(directory="web", html=True), name="web")   # keep last
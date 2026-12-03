import io, json, os, math
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import numpy as np, tensorflow as tf, keras
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

D = os.path.join(os.path.dirname(__file__), "models")
CFG = json.load(open(os.path.join(D, "final_model_config.json")))
LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]  # confirm order with the team

MODELS = []
for f in CFG["model_files"]:
    m = keras.saving.load_model(os.path.join(D, f), compile=False)
    MODELS.append((m, keras.Model(m.inputs, [m.get_layer("re_lu_8").output, m.output])))

app = FastAPI(title="NabdIQ API")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])

def read_signal(raw: bytes, name: str):
    try:
        if name.lower().endswith(".npy"):
            x = np.load(io.BytesIO(raw), allow_pickle=False)
        else:
            x = np.genfromtxt(io.BytesIO(raw), delimiter=",")
            x = x[~np.isnan(x).all(axis=1)]  # drop header row
    except Exception:
        raise HTTPException(400, "Could not read the file. Use .npy or .csv.")
    if x.shape == (12, 2500):
        x = x.T
    if x.shape != (2500, 12) or not np.isfinite(x).all():
        raise HTTPException(400, f"Signal must be 2500 samples x 12 leads (10 s at 250 Hz). Got {x.shape}.")
    return x.astype("float32")

@app.get("/health")
def health():
    return {"ok": True, "models": len(MODELS)}

@app.post("/predict")
async def predict(file: UploadFile, age: float = Form(...), sex: str = Form(...)):
    if not 18 <= age <= 110 or sex not in ("male", "female"):
        raise HTTPException(400, "Age must be 18-110 and sex male or female.")
    x = read_signal(await file.read(), file.filename or "")
    sig = x[None]
    tab = np.array([[(age - CFG["age_mean"]) / CFG["age_sd"], 1.0 if sex == "male" else 0.0]], "float32")
    probs, cams = [], []
    for _, gm in MODELS:
        with tf.GradientTape() as tape:
            acts, out = gm({"signal": sig, "tab": tab}, training=False)
            tape.watch(acts)
            p = out[:, 0]
        g = tape.gradient(p, acts)
        w = tf.reduce_mean(g, axis=1, keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(w * acts, axis=-1))[0].numpy()
        cam = np.interp(np.linspace(0, len(cam) - 1, 2500), np.arange(len(cam)), cam)
        cams.append(cam / (cam.max() + 1e-9))
        probs.append(float(p[0]))
    score = float(np.mean(probs))
    pc = min(max(score, 1e-6), 1 - 1e-6)
    risk = 1 / (1 + math.exp(-(CFG["platt_a"] * math.log(pc / (1 - pc)) + CFG["platt_b"])))
    cam = np.mean(cams, axis=0)
    return {
        "score": round(score, 4), "risk": round(risk, 4),
        "positive": score >= CFG["threshold_primary_sens85"],
        "threshold": CFG["threshold_primary_sens85"],
        "lead_names": LEADS,
        "leads": np.round(x.T, 3).tolist(),
        "cam": np.round(cam / (cam.max() + 1e-9), 3).tolist(),
    }

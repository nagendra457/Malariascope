import json, time
from pathlib import Path
import cv2, numpy as np, torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from backend.models import MODEL_NAMES, DISPLAY, build_model
from backend.gradcam import gradcam
from backend.preprocess import pipeline, to_tensor, _b64
from backend.yolo_detector import detect
from backend.auth import router as auth_router
from backend.admin import router as admin_router

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = FastAPI(title="Malaria Parasite Classifier")
app.include_router(auth_router)
app.include_router(admin_router)
_cache = {}
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")


def available():
    return [n for n in MODEL_NAMES if (ROOT / "models" / f"{n}.pt").exists()]


def load(name):
    if name not in _cache:
        ck = torch.load(ROOT / "models" / f"{name}.pt", map_location=DEVICE)
        m = build_model(name, pretrained=False)
        m.load_state_dict(ck["state"]); m.eval().to(DEVICE)
        _cache[name] = (m, ck["size"], ck["classes"])
    return _cache[name]


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/api/models")
def models():
    return {"available": available(), "display": DISPLAY, "all": MODEL_NAMES}


@app.get("/api/results")
def results():
    f = ROOT / "results" / "summary.json"
    return json.loads(f.read_text()) if f.exists() else {"models": []}





@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form("all")):
    data = await file.read()
    if len(data) > 10_000_000:
        raise HTTPException(413, "Image is larger than 10 MB.")
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise HTTPException(400, "That file is not a readable image. Upload a PNG or JPG.")
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    names = available() if model == "all" else [model]
    if model != "all" and model not in available():
        raise HTTPException(404, f"Model '{model}' is not trained yet. Run train.py first.")
    out = {"pipeline": pipeline(rgb), "predictions": [], "ensemble": None}
    probs = []
    view = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    for n in names:
        m, size, classes = load(n)
        x = to_tensor(rgb, size).unsqueeze(0).to(DEVICE)
        t = time.perf_counter()
        with torch.no_grad():
            p = torch.softmax(m(x), 1)[0].cpu().numpy()
        probs.append(p)
        cam = gradcam(m, n, x, int(p.argmax()), view)
        out["predictions"].append({"model": n, "label": classes[int(p.argmax())], "confidence": float(p.max()),
                                   "probs": {c: float(v) for c, v in zip(classes, p)},
                                   "ms": round((time.perf_counter() - t) * 1000, 1), "cam": _b64(cam)})
    if probs:
        p = np.mean(probs, 0)
        out["ensemble"] = {"label": classes[int(p.argmax())], "confidence": float(p.max()),
                           "probs": {c: float(v) for c, v in zip(classes, p)}}
    return out

@app.post("/api/detect")
async def detect_image(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix
    temp_path = Path("temp_yolo" + suffix)

    try:
        contents = await file.read()
        temp_path.write_bytes(contents)

        detections = detect(str(temp_path))

        return {
            "success": True,
            "detections": detections,
            "count": len(detections)
        }

    finally:
        if temp_path.exists():
            temp_path.unlink()

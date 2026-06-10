"""API FastAPI servant le modèle CIFAR-10 exporté en ONNX.

Route principale :
    POST /predict  -> reçoit une image, renvoie la classe prédite et les probabilités.

Le preprocessing reproduit exactement celui de l'entraînement
(redimensionnement 32x32 + normalisation avec les statistiques CIFAR-10).
"""

import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "cifar10_cnn.onnx"

CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

app = FastAPI(
    title="CIFAR-10 CNN API",
    description="Classification d'images CIFAR-10 via ONNX Runtime.",
)

_session: ort.InferenceSession | None = None


def get_session() -> ort.InferenceSession:
    """Charge la session ONNX une seule fois (lazy loading)."""
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Modèle introuvable : {MODEL_PATH}. "
                "Exécute la cellule d'export ONNX du notebook avant de lancer l'API."
            )
        _session = ort.InferenceSession(
            MODEL_PATH.as_posix(), providers=["CPUExecutionProvider"]
        )
    return _session


def preprocess(image: Image.Image) -> np.ndarray:
    """Image PIL -> tenseur NCHW normalisé, identique au pipeline d'entraînement."""
    image = image.convert("RGB").resize((32, 32))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)
    return arr[np.newaxis, :].astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


@app.get("/")
def index():
    return FileResponse(APP_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_available": MODEL_PATH.exists()}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    logits = get_session().run(None, {"input": preprocess(image)})[0][0]
    probs = softmax(logits)
    order = np.argsort(probs)[::-1]

    return JSONResponse(
        {
            "prediction": CLASSES[int(order[0])],
            "confidence": float(probs[order[0]]),
            "probabilities": [
                {"label": CLASSES[int(i)], "prob": float(probs[i])} for i in order
            ],
        }
    )

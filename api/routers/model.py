from fastapi import APIRouter
import os

router = APIRouter()

MODEL_DIR = "models"

@router.get("/models")
def list_models():
    if not os.path.exists(MODEL_DIR):
        return {"models": []}
    models = [os.path.basename(f) for f in os.listdir(MODEL_DIR) if os.path.isdir(os.path.join(MODEL_DIR, f))]
    return {"models": models}

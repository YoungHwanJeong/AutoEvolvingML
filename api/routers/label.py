from fastapi import APIRouter, Body
from pydantic import BaseModel
from ui.components.labeling_utils import save_labels, load_labels

router = APIRouter()

class LabelItem(BaseModel):
    image_name: str
    version: str
    labels: list

@router.post("/label")
def save_label(item: LabelItem):
    save_labels(item.image_name, item.labels, item.version)
    return {"status": "ok"}

@router.get("/label/{version}/{image_name}")
def get_label(version: str, image_name: str):
    labels = load_labels(image_name, version)
    return {"labels": labels}

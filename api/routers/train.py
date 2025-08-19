from fastapi import APIRouter, Body
from pydantic import BaseModel
from tasks.worker import train_model

router = APIRouter()

class TrainRequest(BaseModel):
    version: str
    public_dataset: str
    user_ratio: float = 0.5
    params: dict = {}

@router.post("/train")
def submit_train_job(req: TrainRequest):
    # Celery에 학습 작업 제출
    job = train_model.delay(req.version, req.public_dataset, req.user_ratio, req.params)
    return {"job_id": job.id, "status": "submitted"}

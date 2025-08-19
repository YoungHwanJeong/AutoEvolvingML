from fastapi import FastAPI
from api.routers import label, job, model, project, train

app = FastAPI(title="AutoEvolvingML API")

app.include_router(label.router, prefix="/label")
app.include_router(job.router, prefix="/job")
app.include_router(model.router, prefix="/model")
app.include_router(project.router, prefix="/project")
app.include_router(train.router, prefix="")

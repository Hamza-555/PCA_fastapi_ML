from fastapi import FastAPI
from api.routes import router

app = FastAPI(title="PCA Image API")
app.include_router(router)

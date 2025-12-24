from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from src.api.routes import router

app = FastAPI(title="PCA Image Explorer")

app.include_router(router)

# serve frontend
app.mount("/ui", StaticFiles(directory="src/api/static", html=True), name="static")

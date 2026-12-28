from fastapi import FastAPI
from api.ml_routes import router as ml_router

app = FastAPI(
    title="AI Energy Advisor API",
    description="API de prévision de la consommation électrique",
    version="1.0.0"
)

app.include_router(ml_router)

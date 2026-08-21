from fastapi import FastAPI

from routers.fraud_router import router as fraud_router
from database import init_db


# =========================================================
# Create FastAPI application
# =========================================================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time credit card fraud detection using XGBoost",
    version="1.0.0"
)

init_db()

# =========================================================
# Include routers
# =========================================================

app.include_router(
    fraud_router
)


# =========================================================
# Home
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Credit Card Fraud Detection API",
        "status": "running",
        "model": "XGBoost"
    }
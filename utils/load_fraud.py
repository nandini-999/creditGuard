import joblib
import json


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

MODEL_PATH = "models/xgboost_fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"
CONFIG_PATH = "models/config.json"
FEATURES_PATH = "models/features.json"


# ---------------------------------------------------------
# Load XGBoost model
# ---------------------------------------------------------

model = joblib.load(MODEL_PATH)


# ---------------------------------------------------------
# Load scaler
# ---------------------------------------------------------

scaler = joblib.load(SCALER_PATH)


# ---------------------------------------------------------
# Load configuration
# ---------------------------------------------------------

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)


threshold = float(config["threshold"])


# ---------------------------------------------------------
# Load features
# ---------------------------------------------------------

with open(FEATURES_PATH, "r") as f:
    feature_data = json.load(f)


features = feature_data["features"]


print("Fraud detection model loaded")
print("Number of features:", len(features))
print("Threshold:", threshold)
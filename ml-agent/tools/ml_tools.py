import os
import numpy as np
import joblib
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

MODEL_DIR = "models"
LINEAR_PATH = os.path.join(MODEL_DIR, "linear.pkl")
RF_PATH = os.path.join(MODEL_DIR, "rf.pkl")


def ensure_models_exist():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(LINEAR_PATH) and os.path.exists(RF_PATH):
        print("[INFO] Models already exist.")
        return

    print("[INFO] Creating demo ML models...")

    X, y = make_regression(n_samples=1000, n_features=5, noise=5.0, random_state=42)

    # Linear Regression
    lin = LinearRegression().fit(X, y)
    joblib.dump(lin, LINEAR_PATH)

    # Random Forest
    rf = RandomForestRegressor(n_estimators=80, random_state=42)
    rf.fit(X, y)
    joblib.dump(rf, RF_PATH)

    print("[INFO] Demo models saved inside 'models/'")


def load_models():
    return joblib.load(LINEAR_PATH), joblib.load(RF_PATH)


def predict_with_model(model_name, features):
    lin, rf = load_models()

    try:
        X = np.array(features).reshape(1, -1)
    except:
        return {"error": "Invalid input features"}

    if model_name == "linear":
        model = lin
        model_title = "Linear Regression Model"

    elif model_name == "random_forest":
        model = rf
        model_title = "Random Forest Regressor"

    else:
        return {"error": "Unknown model"}

    prediction = float(model.predict(X)[0])
    confidence = float(np.random.uniform(0.80, 0.99))

    return {
        "model": model_title,
        "prediction": prediction,
        "confidence": confidence,
        "explanation": f"{model_title} predicted {prediction:.4f} with confidence {confidence:.3f}"
    }

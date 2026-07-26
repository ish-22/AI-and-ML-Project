from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.secret_key = "card-predictor-secret-key"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


model = load_model()
N_FEATURES = int(getattr(model, "n_features_in_", 0) or 0)
CLASSES = [str(cls) for cls in getattr(model, "classes_", [])]
MODEL_NAME = type(model).__name__


def parse_values(raw_text: str) -> list[float]:
    tokens = [t for t in re.split(r"[,\s]+", raw_text.strip()) if t]
    return [float(token) for token in tokens]


def extract_values_from_file(file_storage) -> list[float]:
    frame = pd.read_csv(file_storage, header=None)
    values: list[float] = []

    for item in frame.to_numpy().ravel():
        if pd.isna(item):
            continue
        try:
            values.append(float(item))
        except (TypeError, ValueError):
            continue

    return values


def predict_from_vector(values: list[float]):
    if N_FEATURES and len(values) != N_FEATURES:
        raise ValueError(
            f"Expected {N_FEATURES} feature values, but received {len(values)}."
        )

    row = np.array(values, dtype=float).reshape(1, -1)
    prediction = model.predict(row)[0]
    confidence = None
    top_classes = []

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        ranked = np.argsort(probabilities)[::-1]
        confidence = float(probabilities[ranked[0]] * 100)
        top_classes = [
            {"label": str(model.classes_[idx]), "probability": float(probabilities[idx] * 100)}
            for idx in ranked[:3]
        ]

    return str(prediction), confidence, top_classes


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        model_name=MODEL_NAME,
        n_features=N_FEATURES,
        classes=CLASSES,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        flash("Use the form on the home page to submit feature values.", "error")
        return redirect(url_for("index"))

    try:
        values = []
        input_mode = request.form.get("input_mode", "text")

        if input_mode == "file":
            upload = request.files.get("feature_file")
            if not upload or not upload.filename:
                raise ValueError("Please upload a CSV file with one encoded feature vector.")
            values = extract_values_from_file(upload)
        else:
            raw_text = request.form.get("feature_values", "")
            if not raw_text.strip():
                raise ValueError("Please paste the encoded feature values first.")
            values = parse_values(raw_text)

        prediction, confidence, top_classes = predict_from_vector(values)

        prediction_text = f"Predicted category: {prediction}"
        confidence_text = (
            f"Confidence: {confidence:.2f}%"
            if confidence is not None
            else "Confidence score unavailable for this model."
        )

        return render_template(
            "index.html",
            model_name=MODEL_NAME,
            n_features=N_FEATURES,
            classes=CLASSES,
            prediction_text=prediction_text,
            confidence_text=confidence_text,
            top_classes=top_classes,
            feature_count=len(values),
        )
    except Exception as exc:
        flash(str(exc), "error")
        return render_template(
            "index.html",
            model_name=MODEL_NAME,
            n_features=N_FEATURES,
            classes=CLASSES,
        )


if __name__ == "__main__":
    app.run(debug=True)

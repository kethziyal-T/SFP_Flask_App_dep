"""
Flask application for Sensor Fault Prediction using Random Forest.

Expected project structure:
sensor-fault-prediction/
├── app.py
├── saved_models/
│   └── final_sensor_fault_model.sav
├── outputs/
│   └── sensor_fault_prediction_history.csv   (created automatically)
└── templates/
    ├── index.html
    └── result.html

The saved model package must contain:
{
    "model": fitted_imblearn_pipeline,
    "threshold": optimized_threshold,
    "features": [
        "Operational_Hours",
        "Temperature_C",
        "Vibration_mms",
        "Oil_Level_pct"
    ]
}
"""

from __future__ import annotations

import csv
import logging
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, abort, render_template, request, send_file

# -------------------------------------------------------------------
# 1. Application configuration
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PACKAGE_PATH",
        str(BASE_DIR / "saved_models" / "final_sensor_fault_model.sav"),
    )
)
if not MODEL_PATH.is_absolute():
    MODEL_PATH = BASE_DIR / MODEL_PATH

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_PATH = OUTPUT_DIR / "sensor_fault_prediction_history.csv"

FEATURES = [
    "Operational_Hours",
    "Temperature_C",
    "Vibration_mms",
    "Oil_Level_pct",
]

HISTORY_COLUMNS = [
    "Timestamp_UTC",
    *FEATURES,
    "Failure_Probability",
    "Decision_Threshold",
    "Predicted_Class",
    "Prediction_Status",
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # The form only needs a few values.

logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)

_history_lock = Lock()


# -------------------------------------------------------------------
# 2. Load the saved Random Forest model package once at startup
# -------------------------------------------------------------------

def load_model_package(model_path: Path) -> tuple[Any, float, list[str]]:
    """Load and validate the model, optimized threshold, and feature list."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Place final_sensor_fault_model.sav inside the saved_models folder, "
            "or set MODEL_PACKAGE_PATH to its location."
        )

    # Only load pickle files created by you or from another trusted source.
    with model_path.open("rb") as model_file:
        package = pickle.load(model_file)

    if not isinstance(package, dict):
        raise ValueError("Saved model package must be a dictionary.")

    required_keys = {"model", "threshold", "features"}
    missing_keys = required_keys.difference(package.keys())
    if missing_keys:
        raise ValueError(
            f"Saved model package is missing keys: {sorted(missing_keys)}"
        )

    model = package["model"]
    threshold = float(package["threshold"])
    saved_features = list(package["features"])

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The saved model must support predict_proba(). "
            "Check that you saved the fitted Random Forest pipeline."
        )

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("The saved decision threshold must be between 0 and 1.")

    if saved_features != FEATURES:
        raise ValueError(
            "Feature mismatch between app.py and the saved model.\n"
            f"Expected: {FEATURES}\n"
            f"Saved:    {saved_features}\n"
            "Retrain/save the model with the same four features and order, "
            "or update the form and app configuration consistently."
        )

    return model, threshold, saved_features


model, decision_threshold, model_features = load_model_package(MODEL_PATH)

app.logger.info("Random Forest model loaded from: %s", MODEL_PATH)
app.logger.info("Optimized decision threshold: %.6f", decision_threshold)


# -------------------------------------------------------------------
# 3. Helper functions
# -------------------------------------------------------------------

def get_positive_class_probability(
    fitted_model: Any,
    input_data: pd.DataFrame,
) -> float:
    """Return the probability for failure class 1."""
    probabilities = fitted_model.predict_proba(input_data)

    classes = getattr(fitted_model, "classes_", None)

    # This also supports a Pipeline-like object where classes_ is exposed
    # by its final classifier step.
    if classes is None and hasattr(fitted_model, "named_steps"):
        final_estimator = list(fitted_model.named_steps.values())[-1]
        classes = getattr(final_estimator, "classes_", None)

    if classes is None:
        raise RuntimeError("Unable to identify the model's class labels.")

    class_list = list(classes)
    if 1 not in class_list:
        raise RuntimeError(
            f"Failure class 1 was not found in model classes: {class_list}"
        )

    positive_index = class_list.index(1)
    probability = float(probabilities[0, positive_index])

    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise RuntimeError("The model returned an invalid failure probability.")

    return probability


def read_sensor_inputs(form_data: Any) -> dict[str, float]:
    """Read, convert, and validate the four sensor values from the form."""
    sensor_data: dict[str, float] = {}

    for feature in model_features:
        raw_value = form_data.get(feature, "").strip()

        if not raw_value:
            raise ValueError(f"Please enter a value for {feature}.")

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be a valid number.") from None

        if not np.isfinite(value):
            raise ValueError(f"{feature} must be a finite number.")

        sensor_data[feature] = value

    if sensor_data["Operational_Hours"] < 0:
        raise ValueError("Operational hours cannot be negative.")

    if sensor_data["Vibration_mms"] < 0:
        raise ValueError("Vibration cannot be negative.")

    if not 0 <= sensor_data["Oil_Level_pct"] <= 100:
        raise ValueError("Oil level must be between 0 and 100 percent.")

    return sensor_data


def save_prediction_history(
    sensor_data: dict[str, float],
    probability: float,
    prediction: int,
) -> None:
    """Append a successful web prediction to a CSV history file."""
    status = "Potential Failure" if prediction == 1 else "No Failure Predicted"

    row = {
        "Timestamp_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **sensor_data,
        "Failure_Probability": round(probability, 6),
        "Decision_Threshold": round(decision_threshold, 6),
        "Predicted_Class": prediction,
        "Prediction_Status": status,
    }

    try:
        with _history_lock:
            write_header = not HISTORY_PATH.exists() or HISTORY_PATH.stat().st_size == 0

            with HISTORY_PATH.open("a", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=HISTORY_COLUMNS)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)

    except OSError:
        # Do not interrupt an otherwise valid prediction because logging failed.
        app.logger.exception("Could not save prediction history.")


# -------------------------------------------------------------------
# 4. Routes
# -------------------------------------------------------------------

@app.get("/")
def home():
    """Display the sensor input page."""
    return render_template("index.html")


@app.post("/predict")
def predict():
    """Predict machine failure using the saved Random Forest pipeline."""
    try:
        sensor_data = read_sensor_inputs(request.form)

        # Keep the exact feature order used during model training.
        input_df = pd.DataFrame(
            [[sensor_data[feature] for feature in model_features]],
            columns=model_features,
        )

        # The saved imbalanced-learn pipeline handles inference.
        # Do not apply SMOTE manually and do not load a separate scaler.
        failure_probability = get_positive_class_probability(model, input_df)

        # Use the optimized threshold selected during model training.
        prediction = int(failure_probability >= decision_threshold)

        save_prediction_history(
            sensor_data=sensor_data,
            probability=failure_probability,
            prediction=prediction,
        )

        return render_template(
            "result.html",
            probability=failure_probability,
            prediction=prediction,
            threshold=decision_threshold,
            sensor_data=sensor_data,
        )

    except ValueError as error:
        # Re-render the input form with an error message.
        return (
            render_template("index.html", error_message=str(error)),
            400,
        )

    except Exception:
        app.logger.exception("Prediction failed.")
        return (
            "Prediction could not be completed. Check the model package "
            "and Flask server logs.",
            500,
        )


@app.get("/download-results")
def download_results():
    """Download prediction history generated by this Flask application."""
    if not HISTORY_PATH.is_file():
        abort(404, description="No web prediction history is available yet.")

    return send_file(
        HISTORY_PATH,
        as_attachment=True,
        download_name="sensor_fault_prediction_history.csv",
        mimetype="text/csv",
    )


@app.get("/health")
def health():
    """Simple endpoint to confirm that the application and model are loaded."""
    return {
        "status": "ok",
        "model": "Random Forest",
        "threshold": decision_threshold,
        "features": model_features,
    }


# -------------------------------------------------------------------
# 5. Start the development server
# -------------------------------------------------------------------

if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}

    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=debug_mode,
                )

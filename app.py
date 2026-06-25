"""
House Price Prediction - Flask Web Application

Serves a web UI and predicts house prices using the saved Linear Regression model.
"""

import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

# ---------------------------------------------------------------------------
# Flask app setup
# ---------------------------------------------------------------------------
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"

# Feature names must match training (train.py)
FEATURE_COLUMNS = ["GrLivArea", "BedroomAbvGr", "FullBath"]


def load_model():
    """Load the trained model from disk."""
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


# Load model once at startup
model = load_model()


@app.route("/", methods=["GET", "POST"])
def index():
    """Render the form and return prediction when submitted."""
    predicted_price = None
    error_message = None

    # Default form values for GET requests
    area = request.form.get("area", "1500")
    bedrooms = request.form.get("bedrooms", "3")
    bathrooms = request.form.get("bathrooms", "2")

    if request.method == "POST":
        try:
            area_val = float(area)
            bedrooms_val = int(bedrooms)
            bathrooms_val = int(bathrooms)

            if area_val <= 0 or bedrooms_val < 0 or bathrooms_val < 0:
                raise ValueError("All values must be positive numbers.")

            # Build feature row in the same order as training
            features = pd.DataFrame(
                [
                    {
                        "GrLivArea": area_val,
                        "BedroomAbvGr": bedrooms_val,
                        "FullBath": bathrooms_val,
                    }
                ]
            )

            predicted_price = float(model.predict(features)[0])

        except (ValueError, TypeError):
            error_message = "Please enter valid numbers for all fields."

    return render_template(
        "index.html",
        predicted_price=predicted_price,
        error_message=error_message,
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
    )


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "true").lower() in ("1", "true", "yes")
    host = os.environ.get("FLASK_HOST", "127.0.0.1" if debug else "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    app.run(host=host, port=port, debug=debug)

"""
SqftSense — Flask app
Loads the trained XGBoost model (model/xgb_model.pkl), the fitted scaler
(model/scaler.pkl), and the feature column order (model/columns.json),
then serves a form-based UI for predicting Indian house prices.

Feature set (matches the "House Price Prediction Challenge" Kaggle columns
this model was actually trained on):
    UNDER_CONSTRUCTION, RERA, BHK_NO., SQUARE_FT, READY_TO_MOVE, RESALE,
    LONGITUDE, LATITUDE, POSTED_BY_Dealer, POSTED_BY_Owner

Notes:
- UNDER_CONSTRUCTION and READY_TO_MOVE are complements of each other in the
  source data (a listing is one or the other), so the form only asks once
  and both columns are derived from that single answer.
- POSTED_BY_Dealer / POSTED_BY_Owner are one-hot dummies with "Builder" as
  the implicit dropped baseline (both 0 means Builder).
- In the source dataset the LATITUDE/LONGITUDE columns are swapped (i.e.
  the column named LATITUDE actually holds longitude-range values and vice
  versa). The model was trained on that raw, swapped layout, so at
  inference time we deliberately feed geocoded values into the same
  swapped slots — see build_feature_values() below. Don't "fix" the swap
  here, or predictions will silently be wrong.
- The fitted MinMaxScaler only covers 3 continuous columns —
  SQUARE_FT, LONGITUDE, LATITUDE, in that exact order — not all 10
  features. The other 7 (binary flags / one-hot dummies) are passed to
  the model unscaled, matching how the notebook built X_train. See
  SCALED_COLUMNS and assemble_final_row() below.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import requests
from flask import Flask, render_template, request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# Nominatim's usage policy requires a descriptive User-Agent identifying the app.
NOMINATIM_HEADERS = {"User-Agent": "SqftSense-HousePricePredictor/1.0"}

# Rough India bounding box, used to sanity-check geocoding results.
INDIA_LAT_RANGE = (6.0, 38.0)
INDIA_LON_RANGE = (68.0, 98.0)

# The fitted scaler only covers these 3 continuous columns, in this exact
# order — matches scaler.fit(df[['SQUARE_FT', 'LONGITUDE', 'LATITUDE']]) in
# the training notebook. Every other column is passed to the model as-is.
SCALED_COLUMNS = ["SQUARE_FT", "LONGITUDE", "LATITUDE"]

# index.html lives in static/, not templates/ — point Flask's template
# loader there so render_template() still works unchanged.
app = Flask(__name__, template_folder="static")

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

model = None
scaler = None
columns = None
load_error = None

try:
    model = joblib.load(MODEL_DIR / "xgb_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    with open(MODEL_DIR / "columns.json", "r") as f:
        columns = json.load(f)
    logger.info("Loaded model, scaler, and columns: %s", columns)
except FileNotFoundError as e:
    # App still starts so the UI is browsable / debuggable without the
    # artifacts in place; every predict request will report the problem.
    load_error = (
        f"Model artifacts not found ({e.filename}). Copy xgb_model.pkl, "
        f"scaler.pkl, and columns.json into {MODEL_DIR}/ before predicting."
    )
    logger.warning(load_error)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def geocode_address(address: str):
    """Resolve a free-text address to (lat, lon) using OpenStreetMap Nominatim.

    Returns (lat, lon, display_name) on success, or (None, None, error_message).
    """
    params = {
        "q": address if "india" in address.lower() else f"{address}, India",
        "format": "json",
        "limit": 1,
        "countrycodes": "in",
    }
    try:
        resp = requests.get(
            NOMINATIM_URL, params=params, headers=NOMINATIM_HEADERS, timeout=8
        )
        resp.raise_for_status()
        results = resp.json()
    except requests.RequestException as e:
        logger.error("Geocoding request failed: %s", e)
        return None, None, "Couldn't reach the geocoding service. Try again in a moment."

    if not results:
        return None, None, "Couldn't find that location. Try a more specific address (e.g. add locality and city)."

    lat = float(results[0]["lat"])
    lon = float(results[0]["lon"])

    if not (INDIA_LAT_RANGE[0] <= lat <= INDIA_LAT_RANGE[1]) or not (
        INDIA_LON_RANGE[0] <= lon <= INDIA_LON_RANGE[1]
    ):
        return None, None, "That location resolved outside India — please refine the address."

    return lat, lon, results[0].get("display_name", address)


def build_feature_values(
    bhk: float,
    square_ft: float,
    lat: float,
    lon: float,
    ready_to_move: int,
    rera: int,
    resale: int,
    posted_by: str,
):
    """Return the raw (unscaled) feature values keyed by column name.

    Reproduces the notebook's swapped LATITUDE/LONGITUDE convention: the
    geocoded longitude is placed in the 'LATITUDE' slot and the geocoded
    latitude in the 'LONGITUDE' slot, matching how the training data was
    laid out. This is intentional, not a bug — see module docstring.
    """
    return {
        "UNDER_CONSTRUCTION": 1 - ready_to_move,
        "RERA": rera,
        "BHK_NO.": bhk,
        "SQUARE_FT": square_ft,
        "READY_TO_MOVE": ready_to_move,
        "RESALE": resale,
        "LONGITUDE": lat,
        "LATITUDE": lon,
        "POSTED_BY_Dealer": 1 if posted_by == "Dealer" else 0,
        "POSTED_BY_Owner": 1 if posted_by == "Owner" else 0,
    }


def assemble_final_row(values: dict):
    """Scale SCALED_COLUMNS with the fitted scaler, leave everything else
    untouched, then lay the result out in columns.json order.
    """
    try:
        to_scale = np.array([[values[c] for c in SCALED_COLUMNS]], dtype=float)
    except KeyError as missing:
        raise ValueError(
            f"SCALED_COLUMNS references a feature build_feature_values() "
            f"doesn't produce: {missing}."
        )
    scaled = scaler.transform(to_scale)[0]
    values = dict(values)  # don't mutate the caller's dict
    for name, scaled_value in zip(SCALED_COLUMNS, scaled):
        values[name] = scaled_value

    try:
        row = [values[col] for col in columns]
    except KeyError as missing:
        raise ValueError(
            f"columns.json references a feature this app doesn't know how to "
            f"build: {missing}. Update build_feature_values() to match."
        )
    return np.array(row, dtype=float).reshape(1, -1)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", load_error=load_error)


@app.route("/predict", methods=["POST"])
def predict():
    if load_error:
        return render_template("index.html", load_error=load_error), 503

    form_bhk = request.form.get("bhk", "").strip()
    form_sqft = request.form.get("square_ft", "").strip()
    address = request.form.get("address", "").strip()
    construction_status = request.form.get("construction_status", "").strip()
    rera_raw = request.form.get("rera", "").strip()
    resale_raw = request.form.get("resale", "").strip()
    posted_by = request.form.get("posted_by", "").strip()

    errors = []
    bhk = square_ft = None

    if not address:
        errors.append("Enter a location — locality, city is enough.")
    try:
        bhk = float(form_bhk)
        if bhk <= 0 or bhk > 20:
            errors.append("BHK should be a realistic value between 1 and 20.")
    except ValueError:
        errors.append("BHK must be a number.")
    try:
        square_ft = float(form_sqft)
        if square_ft <= 0 or square_ft > 50000:
            errors.append("Square footage should be a realistic positive value.")
    except ValueError:
        errors.append("Square footage must be a number.")

    if construction_status not in ("ready", "under_construction"):
        errors.append("Select the construction status.")
    if rera_raw not in ("yes", "no"):
        errors.append("Select whether the listing is RERA approved.")
    if resale_raw not in ("yes", "no"):
        errors.append("Select whether it's a resale property.")
    if posted_by not in ("Owner", "Dealer", "Builder"):
        errors.append("Select who posted the listing.")

    if errors:
        return render_template("index.html", load_error=load_error, errors=errors, form=request.form)

    ready_to_move = 1 if construction_status == "ready" else 0
    rera = 1 if rera_raw == "yes" else 0
    resale = 1 if resale_raw == "yes" else 0

    lat, lon, geo_info = geocode_address(address)
    if lat is None:
        return render_template(
            "index.html", load_error=load_error, errors=[geo_info], form=request.form
        )

    try:
        values = build_feature_values(
            bhk, square_ft, lat, lon, ready_to_move, rera, resale, posted_by
        )
        features_final = assemble_final_row(values)
        prediction_lakhs = float(model.predict(features_final)[0])
    except Exception as e:
        logger.exception("Prediction failed")
        return render_template(
            "index.html",
            load_error=load_error,
            errors=[f"Prediction failed: {e}"],
            form=request.form,
        )

    return render_template(
        "index.html",
        load_error=load_error,
        result={
            "price_lakhs": round(prediction_lakhs, 2),
            "price_display": f"₹{prediction_lakhs / 100:,.2f} Cr"
            if prediction_lakhs >= 100
            else f"₹{prediction_lakhs:,.2f} L",
            "matched_location": geo_info,
            "bhk": bhk,
            "square_ft": square_ft,
        },
        form=request.form,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
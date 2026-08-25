# SqftSense — Flask App

Form-based UI that serves your trained XGBoost house-price model.

## Layout

```
app.py
requirements.txt
README.md
static/
    index.html
model/
    xgb_model.pkl
    scaler.pkl
    columns.json
```

`app.py` points Flask's template loader at `static/` (`template_folder="static"`)
so `render_template("index.html")` finds it there instead of the usual
`templates/` folder.

## Setup

1. Copy your trained artifacts into `model/`:
   - `model/xgb_model.pkl`
   - `model/scaler.pkl`
   - `model/columns.json`

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run:
   ```
   python app.py
   ```
   Visit http://127.0.0.1:5000

## How prediction works

- User enters a location (free text), BHK, and square footage.
- The location is geocoded server-side via OpenStreetMap's Nominatim API
  (no API key required) into latitude/longitude.
- `app.py` reproduces the LATITUDE/LONGITUDE column swap from the training
  notebook (`eda_2.ipynb`) — see the docstring in `build_feature_row()`
  before changing that logic, since "fixing" the swap will silently break
  predictions against the model as currently trained.
- Features are scaled with `scaler.pkl` and passed to `xgb_model.pkl`;
  the output is in ₹ Lakhs and is displayed in Lakhs or Cr depending on size.

## Notes

- Nominatim's free tier is rate-limited and asks for a descriptive
  User-Agent (already set) and reasonable request volume — fine for a demo,
  but swap in a paid geocoder (Google/Mapbox) before any real traffic.
- Input is validated server-side (BHK 1–20, sqft up to 50,000, location
  required, geocoded result checked against an India bounding box) and
  errors are shown inline without losing the user's other entries.
- `app.py` still boots if the model artifacts are missing, and shows a
  warning banner instead of crashing — useful while wiring this up.
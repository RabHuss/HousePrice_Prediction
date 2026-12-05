from pathlib import Path
import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Load Linear Regression
linear_model = joblib.load(
    os.path.join(MODEL_DIR, "house_price_model.pkl")
)

# Load Random Forest
random_forest_model = joblib.load(
    os.path.join(MODEL_DIR, "random_forest_house_prices.pkl")
)

# Load Logistic Regression
logistic_model = joblib.load(
    os.path.join(MODEL_DIR, "logistic_regression_pipeline.pkl")
)

# Aliases used by the prediction routes
classifier = logistic_model
random_forest = random_forest_model
linear_regression = linear_model

if hasattr(random_forest_model, "feature_names_in_"):
    RF_FEATURES = list(random_forest_model.feature_names_in_)
elif hasattr(linear_model, "feature_names_in_"):
    RF_FEATURES = list(linear_model.feature_names_in_)
else:
    RF_FEATURES = []

if hasattr(linear_model, "feature_names_in_"):
    LINEAR_FEATURES = list(linear_model.feature_names_in_)
else:
    LINEAR_FEATURES = ["Carpet Area", "BHK"]

TRAINING_DEFAULTS = {
    "Index": 0.0,
    "Dimensions": 0.0,
    "Plot Area": 0.0,
}

CATEGORY_DEFAULTS = {
    "Transaction": "",
    "Furnishing": "",
    "overlooking": "",
    "Car Parking": "",
    "Ownership": "",
}

CATEGORY_OPTIONS = {
    "Transaction": ["New Property", "Resale"],
    "Furnishing": ["Unfurnished", "Semi-Furnished", "Furnished"],
    "overlooking": ["Main Road", "Garden/Park", "Pool", "Sea facing"],
    "Car Parking": ["", "1 Covered", "1 Open", "2 Covered", "2 Open"],
    "Ownership": ["Freehold", "Leasehold", "Co-operative Society"],
}

CAR_PARKING_SUGGESTIONS = CATEGORY_OPTIONS["Car Parking"]

print("All three models loaded successfully!")


def parse_number(form, *names, default=0.0):
    for name in names:
        raw = form.get(name)
        if raw not in (None, ""):
            try:
                value = float(str(raw).replace(",", "").strip())
                if np.isfinite(value):
                    return value
            except (TypeError, ValueError):
                continue
    return default


def build_model_row(form):
    carpet_area = parse_number(form, "carpet_area", "carpet area", "area", "Dimensions")
    bhk = parse_number(form, "bhk", "BHK")
    bathroom = parse_number(form, "bathroom", "Bathroom", "bathrooms")
    balcony = parse_number(form, "balcony", "Balcony", "balconies")
    floor_level = parse_number(form, "floor_level", "floor")
    total_floors = parse_number(form, "total_building_floors", "total_floors")

    ratio = floor_level / total_floors if total_floors > 0 else 0.0
    if floor_level == total_floors or ratio > 0.70:
        floor_category_encoded = 3
    elif floor_level <= 3:
        floor_category_encoded = 1
    elif floor_level > 10:
        floor_category_encoded = 3
    else:
        floor_category_encoded = 2

    if not RF_FEATURES:
        raise RuntimeError("The 268-feature model does not expose its feature names.")

    values = {feature: 0.0 for feature in RF_FEATURES}
    numeric_values = {
        "Index": TRAINING_DEFAULTS["Index"],
        "Bathroom": bathroom,
        "Balcony": balcony,
        "Dimensions": TRAINING_DEFAULTS["Dimensions"],
        "Plot Area": TRAINING_DEFAULTS["Plot Area"],
        "BHK": bhk,
        "floor_level": floor_level,
        "total_building_floors": total_floors,
        "Floor_Category_encoded": float(floor_category_encoded),
    }
    for name, value in numeric_values.items():
        if name in values:
            values[name] = value

    selected_categories = {
        "Transaction": str(form.get("transaction", CATEGORY_DEFAULTS["Transaction"])).strip(),
        "Furnishing": str(form.get("furnishing", CATEGORY_DEFAULTS["Furnishing"])).strip(),
        "overlooking": str(form.get("overlooking", CATEGORY_DEFAULTS["overlooking"])).strip(),
        "Car Parking": str(form.get("car_parking", CATEGORY_DEFAULTS["Car Parking"])).strip(),
        "Ownership": str(form.get("ownership", CATEGORY_DEFAULTS["Ownership"])).strip(),
    }

    for feature in RF_FEATURES:
        for column, selected in selected_categories.items():
            prefix = column + "_"
            if feature.startswith(prefix) and feature[len(prefix):] == selected:
                values[feature] = 1.0

    row = pd.DataFrame([[values[name] for name in RF_FEATURES]], columns=RF_FEATURES)
    if row.shape[1] != 268:
        raise RuntimeError(f"Feature construction produced {row.shape[1]} columns; expected 268.")
    if row.isna().any().any():
        raise RuntimeError("Feature construction unexpectedly produced missing values.")
    return row, carpet_area, bhk


def format_naira(value):
    return f"₦{value:,.2f}"


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    submitted = request.form.to_dict() if request.method == "POST" else {}

    if request.method == "POST":
        try:
            model_row, carpet_area, bhk = build_model_row(request.form)

            class_prediction = int(classifier.predict(model_row)[0])
            class_names = {0: "Affordable", 1: "Expensive"}
            class_label = class_names.get(class_prediction, str(class_prediction))
            class_probability = None

            predict_proba = getattr(classifier, "predict_proba", None)
            if predict_proba is not None:
                probabilities = predict_proba(model_row)[0]
                class_index = list(classifier.classes_).index(class_prediction)
                class_probability = float(probabilities[class_index]) * 100

            total_price = float(random_forest.predict(model_row)[0])
            linear_row = pd.DataFrame([[carpet_area, bhk]], columns=LINEAR_FEATURES)
            price_per_sqft = float(linear_regression.predict(linear_row)[0])

            result = {
                "classification": class_label,
                "class_probability": class_probability,
                "total_price": total_price,
                "price_per_sqft": price_per_sqft,
                "carpet_area": carpet_area,
                "bhk": bhk,
                "feature_count": model_row.shape[1],
            }
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            app.logger.exception("Prediction failed")
            error = f"Prediction could not be completed. Check the model files and inputs. Details: {exc}"

    return render_template(
        "index.html",
        result=result,
        error=error,
        submitted=submitted,
        category_options=CATEGORY_OPTIONS,
        category_defaults=CATEGORY_DEFAULTS,
        parking_suggestions=CAR_PARKING_SUGGESTIONS,
    )


@app.route("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": True,
        "shared_feature_count": len(RF_FEATURES),
        "linear_feature_count": len(LINEAR_FEATURES),
    }


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

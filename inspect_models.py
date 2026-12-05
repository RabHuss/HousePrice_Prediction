
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

models = {
    "Linear Regression": "house_price_model.pkl",
    "Random Forest": "random_forest_house_prices.pkl",
    "Logistic Regression": "logistic_regression_pipeline.pkl"
}

for model_name, filename in models.items():

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    model = joblib.load(os.path.join(MODEL_DIR, filename))

    print("Model type:", type(model))

    # Check expected features
    if hasattr(model, "n_features_in_"):
        print("Number of input features:", model.n_features_in_)

    if hasattr(model, "feature_names_in_"):
        print("Feature names:")
        print(model.feature_names_in_)

    # Check pipeline steps
    if hasattr(model, "steps"):
        print("\nPipeline steps:")

        for step_name, step in model.steps:
            print(step_name, ":", type(step))

    # Check prediction classes
    if hasattr(model, "classes_"):
        print("Classification classes:", model.classes_)

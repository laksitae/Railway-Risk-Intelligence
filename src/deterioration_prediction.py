
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# File paths
DATA_PATH = "dataset/processed/railway_features.csv"

MODEL_PATH = "models/deterioration_model.pkl"

METRICS_PATH = "reports/model_comparison.csv"

PREDICTIONS_PATH = (
    "dataset/processed/test_predictions.csv"
)


# Input features
NUMERIC_FEATURES = [
    "track_age",
    "traffic_density",
    "axle_load",
    "temperature",
    "rainfall",
    "vibration_level",
    "track_deformation",
    "corrosion_level",
    "maintenance_frequency",
    "inspection_interval",
    "age_traffic_interaction",
    "environmental_stress",
    "infrastructure_condition",
    "maintenance_gap",
    "heavy_traffic",
    "older_track",
    "high_axle_load",
    "combined_stress",
    "traffic_maintenance_pressure"
]

CATEGORICAL_FEATURES = [
    "track_age_group"
]

TARGET = "deterioration_score"


def load_data():
    """Load the feature-engineered dataset."""

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Feature dataset not found. "
            "Run feature engineering first."
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully:", df.shape)

    return df


def prepare_data(df):
    """Separate input features and target variable."""

    required_columns = (
        NUMERIC_FEATURES +
        CATEGORICAL_FEATURES +
        [TARGET]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X = df[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]

    y = df[TARGET]

    if X.isnull().any().any() or y.isnull().any():
        raise ValueError(
            "Missing values found. Check preprocessing."
        )

    print("Input features:", X.shape[1])
    print("Target variable:", TARGET)

    return X, y


def create_preprocessor():
    """Encode categorical features."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="passthrough"
    )

    return preprocessor


def evaluate_model(model, X_test, y_test, model_name):
    """Calculate regression evaluation metrics."""

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    }


def train_models(X_train, X_test, y_train, y_test):
    """Train and compare two regression models."""

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    }

    results = []
    trained_models = {}

    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                ("regressor", estimator)
            ]
        )

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
            name
        )

        results.append(metrics)
        trained_models[name] = pipeline

        print(f"{name} training completed.")
        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"R2 Score: {metrics['R2_Score']:.4f}")

    return results, trained_models


def save_results(results, trained_models, X_test, y_test):

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("dataset/processed", exist_ok=True)

    results_df = pd.DataFrame(results)

    # Select the model with the lowest RMSE.
    best_index = results_df["RMSE"].idxmin()

    best_model_name = results_df.loc[
        best_index, "Model"
    ]

    best_model = trained_models[best_model_name]

    # Save selected model.
    joblib.dump(best_model, MODEL_PATH)

    # Save comparison metrics.
    results_df.to_csv(
        METRICS_PATH,
        index=False
    )

    # Save test-set predictions.
    predictions = best_model.predict(X_test)

    prediction_df = pd.DataFrame({
        "Actual_Deterioration_Score": y_test.values,
        "Predicted_Deterioration_Score": predictions
    })

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("\nMODEL COMPARISON")
    print("=" * 55)
    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best_model_name)
    print("Saved model:", MODEL_PATH)
    print("Saved metrics:", METRICS_PATH)
    print("Saved predictions:", PREDICTIONS_PATH)

    return best_model_name


def main():

    print("=" * 55)
    print("RAILWAY DETERIORATION PREDICTION")
    print("=" * 55)

    df = load_data()

    X, y = prepare_data(df)

    # Split into training and testing datasets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nDATA SPLIT")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    results, trained_models = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    best_model_name = save_results(
        results,
        trained_models,
        X_test,
        y_test
    )

    print("\nSELECTED MODEL:", best_model_name)
    print("\nDETERIORATION PREDICTION COMPLETED!")


if __name__ == "__main__":
    main()


import os
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

DATA_PATH = "dataset/processed/railway_features.csv"

MODEL_PATH = "models/anomaly_detection_model.pkl"

OUTPUT_PATH = "dataset/processed/railway_anomalies.csv"

SUMMARY_PATH = "reports/anomaly_detection_summary.csv"


# --------------------------------------------------
# SELECT INPUT FEATURES
# --------------------------------------------------

FEATURE_COLUMNS = [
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


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    if data[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError(
            "Missing values found in anomaly detection features."
        )

    return data


# --------------------------------------------------
# BUILD ISOLATION FOREST MODEL
# --------------------------------------------------

def build_model():

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("isolation_forest", IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        ))
    ])

    return model


# --------------------------------------------------
# DETECT ANOMALIES
# --------------------------------------------------

def detect_anomalies(data, model):

    print("\nTRAINING ISOLATION FOREST")
    print("=" * 45)

    X = data[FEATURE_COLUMNS]

    # Fit the unsupervised anomaly detection model.
    model.fit(X)

    # Predict normal and anomalous observations.
    predictions = model.predict(X)

    # Obtain anomaly scores.
    decision_scores = model.decision_function(X)

    results = pd.DataFrame({
        "track_id": data["track_id"],
        "anomaly_prediction": predictions,
        "anomaly_score": decision_scores
    })

    # Convert predictions into readable labels.
    results["anomaly_status"] = results[
        "anomaly_prediction"
    ].map({
        1: "Normal",
        -1: "Anomaly"
    })

    results["anomaly_score"] = results[
        "anomaly_score"
    ].round(5)

    # Include measurements for interpretation.
    for column in FEATURE_COLUMNS:
        results[column] = data[column].values

    return results


# --------------------------------------------------
# GENERATE SUMMARY
# --------------------------------------------------

def generate_summary(results):

    summary = (
        results.groupby("anomaly_status")
        .agg(
            track_count=("track_id", "count"),
            average_anomaly_score=("anomaly_score", "mean"),
            minimum_anomaly_score=("anomaly_score", "min"),
            maximum_anomaly_score=("anomaly_score", "max")
        )
        .reset_index()
    )

    return summary.round(5)


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(results, summary, model):

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("dataset/processed", exist_ok=True)

    results.to_csv(OUTPUT_PATH, index=False)

    summary.to_csv(SUMMARY_PATH, index=False)

    joblib.dump(model, MODEL_PATH)

    print("\nFILES SAVED")
    print("=" * 45)
    print(MODEL_PATH)
    print(OUTPUT_PATH)
    print(SUMMARY_PATH)


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nRAILWAY INFRASTRUCTURE ANOMALY DETECTION")
    print("=" * 55)

    data = load_data()

    print("Dataset loaded:", data.shape)
    print("Features selected:", len(FEATURE_COLUMNS))

    model = build_model()

    results = detect_anomalies(data, model)

    summary = generate_summary(results)

    save_outputs(results, summary, model)

    print("\nANOMALY DETECTION SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False))

    anomalies = results[
        results["anomaly_status"] == "Anomaly"
    ]

    print("\nDETECTED ANOMALIES")
    print("=" * 55)
    print("Total anomalies:", len(anomalies))

    print("\nTOP 10 ANOMALOUS TRACKS")
    print(
        anomalies.sort_values(
            "anomaly_score"
        ).head(10).to_string(index=False)
    )

    print("\nPHASE 8 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

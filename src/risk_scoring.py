
import os
import joblib
import pandas as pd
import numpy as np


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

DATA_PATH = "dataset/processed/railway_features.csv"

DETERIORATION_MODEL_PATH = "models/deterioration_model.pkl"
CLASSIFICATION_MODEL_PATH = "models/risk_classification_model.pkl"

OUTPUT_PATH = "dataset/processed/railway_risk_scores.csv"
SUMMARY_PATH = "reports/risk_score_summary.csv"


# --------------------------------------------------
# RISK CATEGORY MAPPING
# --------------------------------------------------

CLASS_MAPPING = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Critical"
}

CATEGORY_SEVERITY = {
    "Low": 0,
    "Medium": 33.33,
    "High": 66.67,
    "Critical": 100
}


# --------------------------------------------------
# LOAD DATA AND TRAINED MODELS
# --------------------------------------------------

def load_resources():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not os.path.exists(DETERIORATION_MODEL_PATH):
        raise FileNotFoundError("Deterioration model not found.")

    if not os.path.exists(CLASSIFICATION_MODEL_PATH):
        raise FileNotFoundError("Classification model not found.")

    data = pd.read_csv(DATA_PATH)

    deterioration_model = joblib.load(DETERIORATION_MODEL_PATH)
    classification_model = joblib.load(CLASSIFICATION_MODEL_PATH)

    return data, deterioration_model, classification_model


# --------------------------------------------------
# GET MODEL INPUT FEATURES
# --------------------------------------------------

def get_features(model, data):

    # Use the feature names and order stored in the model.
    feature_names = getattr(model, "feature_names_in_", None)

    if feature_names is None:
        raise ValueError(
            "The model does not contain stored feature names. "
            "Check the original training code."
        )

    feature_names = list(feature_names)

    missing_features = [
        feature for feature in feature_names
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    return data[feature_names]


# --------------------------------------------------
# CALCULATE RISK SCORES
# --------------------------------------------------

def calculate_risk_scores(
    data,
    deterioration_model,
    classification_model
):

    print("\nGENERATING RISK SCORES")
    print("=" * 45)

    # Prepare the inputs independently for each model.
    X_deterioration = get_features(deterioration_model, data)
    X_classification = get_features(classification_model, data)

    # Predict deterioration.
    deterioration_predictions = deterioration_model.predict(
        X_deterioration
    )

    # Keep predictions within the 0-100 scale.
    deterioration_predictions = np.clip(
        deterioration_predictions, 0, 100
    )

    # Predict numerical risk categories.
    category_predictions = classification_model.predict(
        X_classification
    )

    # Convert numerical predictions into readable labels.
    predicted_categories = [
        CLASS_MAPPING[int(value)]
        for value in category_predictions
    ]

    # Convert categories into numerical severity scores.
    category_severity = [
        CATEGORY_SEVERITY[category]
        for category in predicted_categories
    ]

    # Composite risk score.
    final_risk_scores = (
        0.60 * deterioration_predictions
        + 0.40 * np.array(category_severity)
    )

    final_risk_scores = np.clip(final_risk_scores, 0, 100)

    # Assign score-based risk bands.
    score_bands = []

    for score in final_risk_scores:

        if score < 25:
            score_bands.append("Low")

        elif score < 50:
            score_bands.append("Medium")

        elif score < 75:
            score_bands.append("High")

        else:
            score_bands.append("Critical")

    # Create output dataframe.
    results = pd.DataFrame({
        "track_id": data["track_id"],
        "predicted_deterioration_score": np.round(
            deterioration_predictions, 2
        ),
        "predicted_risk_category": predicted_categories,
        "category_severity_score": np.round(
            category_severity, 2
        ),
        "final_risk_score": np.round(
            final_risk_scores, 2
        ),
        "risk_score_band": score_bands
    })

    return results


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(results):

    os.makedirs("dataset/processed", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Save individual track risk scores.
    results.to_csv(OUTPUT_PATH, index=False)

    # Generate a summary for each score band.
    summary = (
        results.groupby("risk_score_band")
        .agg(
            track_count=("track_id", "count"),
            average_risk_score=("final_risk_score", "mean"),
            maximum_risk_score=("final_risk_score", "max")
        )
        .reset_index()
    )

    summary["average_risk_score"] = (
        summary["average_risk_score"].round(2)
    )

    summary["maximum_risk_score"] = (
        summary["maximum_risk_score"].round(2)
    )

    summary.to_csv(SUMMARY_PATH, index=False)

    print("\nFILES SAVED SUCCESSFULLY")
    print("=" * 45)
    print(OUTPUT_PATH)
    print(SUMMARY_PATH)

    return summary


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nRAILWAY INFRASTRUCTURE RISK SCORING")
    print("=" * 55)

    data, deterioration_model, classification_model = (
        load_resources()
    )

    print("\nDataset loaded:", data.shape)
    print("Deterioration model loaded.")
    print("Classification model loaded.")

    results = calculate_risk_scores(
        data,
        deterioration_model,
        classification_model
    )

    summary = save_results(results)

    print("\nRISK SCORE SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False))

    print("\nRISK SCORE PREVIEW")
    print("=" * 55)
    print(results.head(10).to_string(index=False))

    print("\nOVERALL STATISTICS")
    print("=" * 55)
    print(
        "Average risk score:",
        round(results["final_risk_score"].mean(), 2)
    )

    print(
        "Maximum risk score:",
        round(results["final_risk_score"].max(), 2)
    )

    print(
        "Minimum risk score:",
        round(results["final_risk_score"].min(), 2)
    )

    print("\nPHASE 7 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

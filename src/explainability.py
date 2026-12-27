
import os
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import issparse


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

DATA_PATH = "dataset/processed/railway_features.csv"

REGRESSION_MODEL_PATH = "models/deterioration_model.pkl"
CLASSIFICATION_MODEL_PATH = "models/risk_classification_model.pkl"

REPORT_DIR = "reports"
FIGURE_DIR = "reports/figures"

SAMPLE_SIZE = 300


# --------------------------------------------------
# LOAD DATA AND MODELS
# --------------------------------------------------

def load_resources():

    data = pd.read_csv(DATA_PATH)

    regression_model = joblib.load(REGRESSION_MODEL_PATH)
    classification_model = joblib.load(CLASSIFICATION_MODEL_PATH)

    return data, regression_model, classification_model


# --------------------------------------------------
# TRANSFORM FEATURES USING TRAINED PIPELINE
# --------------------------------------------------

def transform_features(model, data):

    feature_names = list(model.feature_names_in_)

    missing = [
        feature for feature in feature_names
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = data[feature_names]

    preprocessor = model.named_steps["preprocessor"]

    X_transformed = preprocessor.transform(X)

    if issparse(X_transformed):
        X_transformed = X_transformed.toarray()

    transformed_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=transformed_names,
        index=X.index
    )

    return X_transformed


# --------------------------------------------------
# SAVE FEATURE IMPORTANCE
# --------------------------------------------------

def save_importance(values, feature_names, filename):

    importance = np.mean(
        np.abs(values),
        axis=0
    )

    result = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": importance
    })

    result = result.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    result.to_csv(
        os.path.join(REPORT_DIR, filename),
        index=False
    )

    return result


# --------------------------------------------------
# EXPLAIN DETERIORATION PREDICTION
# --------------------------------------------------

def explain_deterioration(model, X_sample):

    print("\nEXPLAINING DETERIORATION MODEL")
    print("=" * 50)

    estimator = model.named_steps["regressor"]

    explainer = shap.TreeExplainer(estimator)

    shap_values = explainer.shap_values(
        X_sample,
        check_additivity=False
    )

    importance = save_importance(
        shap_values,
        X_sample.columns,
        "deterioration_shap_importance.csv"
    )

    # Generate SHAP summary plot.
    plt.figure()

    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        max_display=15
    )

    plt.title("SHAP Summary - Deterioration Prediction")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "deterioration_shap_summary.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTOP DETERIORATION FEATURES")
    print(importance.head(10).to_string(index=False))

    return importance


# --------------------------------------------------
# HANDLE CLASSIFICATION SHAP OUTPUT
# --------------------------------------------------

def aggregate_classification_shap(shap_values):

    if isinstance(shap_values, list):

        arrays = [
            np.asarray(values)
            for values in shap_values
        ]

        return np.mean(
            np.stack(arrays, axis=0),
            axis=(0, 1)
        )

    values = np.asarray(shap_values)

    if values.ndim == 2:
        return np.mean(np.abs(values), axis=0)

    if values.ndim == 3:

        # Format: samples, features, classes
        if values.shape[1] == len(
            classification_feature_names
        ):
            return np.mean(
                np.abs(values),
                axis=(0, 2)
            )

        # Format: classes, samples, features
        if values.shape[2] == len(
            classification_feature_names
        ):
            return np.mean(
                np.abs(values),
                axis=(0, 1)
            )

    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )


# --------------------------------------------------
# EXPLAIN RISK CLASSIFICATION
# --------------------------------------------------

classification_feature_names = []


def explain_classification(model, X_sample):

    global classification_feature_names

    print("\nEXPLAINING RISK CLASSIFICATION MODEL")
    print("=" * 50)

    estimator = model.named_steps["classifier"]

    classification_feature_names = list(X_sample.columns)

    explainer = shap.TreeExplainer(estimator)

    shap_values = explainer.shap_values(
        X_sample,
        check_additivity=False
    )

    importance_values = aggregate_classification_shap(
        shap_values
    )

    importance = pd.DataFrame({
        "Feature": X_sample.columns,
        "Mean_Absolute_SHAP": importance_values
    })

    importance = importance.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    importance.to_csv(
        os.path.join(
            REPORT_DIR,
            "risk_classification_shap_importance.csv"
        ),
        index=False
    )

    # Create classification feature-importance plot.
    top_features = importance.head(15).sort_values(
        "Mean_Absolute_SHAP"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["Feature"],
        top_features["Mean_Absolute_SHAP"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Feature")

    plt.title(
        "SHAP Feature Importance - Risk Classification"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "risk_classification_shap_importance.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTOP CLASSIFICATION FEATURES")
    print(importance.head(10).to_string(index=False))

    return importance


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nRAILWAY INFRASTRUCTURE EXPLAINABLE AI")
    print("=" * 60)

    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    data, regression_model, classification_model = (
        load_resources()
    )

    print("Dataset loaded:", data.shape)

    # Use the same rows for both model explanations.
    sample = data.sample(
        n=min(SAMPLE_SIZE, len(data)),
        random_state=42
    )

    # Transform using each trained pipeline.
    X_regression = transform_features(
        regression_model,
        sample
    )

    X_classification = transform_features(
        classification_model,
        sample
    )

    print("Sample records:", len(sample))
    print("Transformed features:", X_regression.shape[1])

    # Explain deterioration model.
    explain_deterioration(
        regression_model,
        X_regression
    )

    # Explain classification model.
    explain_classification(
        classification_model,
        X_classification
    )

    print("\nPHASE 9 COMPLETED SUCCESSFULLY!")

    print("\nGENERATED OUTPUTS:")
    print(
        "reports/deterioration_shap_importance.csv"
    )
    print(
        "reports/risk_classification_shap_importance.csv"
    )
    print(
        "reports/figures/deterioration_shap_summary.png"
    )
    print(
        "reports/figures/risk_classification_shap_importance.png"
    )


if __name__ == "__main__":
    main()


import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


DATA_PATH = "dataset/processed/railway_features.csv"

MODEL_PATH = "models/risk_classification_model.pkl"
METRICS_PATH = "reports/risk_classification_metrics.csv"
REPORT_PATH = "reports/risk_classification_report.txt"
CONFUSION_PATH = "reports/risk_confusion_matrix.csv"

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

CATEGORICAL_FEATURES = ["track_age_group"]

TARGET = "risk_category"

RISK_CLASSES = [
    "Low",
    "Medium",
    "High",
    "Critical"
]

CLASS_MAPPING = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3
}

INVERSE_MAPPING = {
    value: key
    for key, value in CLASS_MAPPING.items()
}


def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Feature dataset not found."
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded:", df.shape)

    return df


def prepare_data(df):

    required_columns = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET]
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
    ].copy()

    # Convert text categories into numerical labels.
    y = df[TARGET].map(CLASS_MAPPING)

    if y.isnull().any():
        raise ValueError(
            "Unknown risk category detected."
        )

    y = y.astype(int)

    if X.isnull().any().any():
        raise ValueError(
            "Missing values found in input features."
        )

    print("\nRISK CATEGORY DISTRIBUTION")
    print(
        df[TARGET].value_counts()
    )

    print("\nCLASS ENCODING")
    print(CLASS_MAPPING)

    return X, y


def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="passthrough"
    )


def evaluate_model(model, X_test, y_test, name):

    predictions = model.predict(X_test).astype(int)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": f1
    }


def train_models(X_train, X_test, y_train, y_test):

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=4,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    }

    results = []
    trained_models = {}

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                ("classifier", estimator)
            ]
        )

        if name == "XGBoost":

            pipeline.fit(
                X_train,
                y_train,
                classifier__sample_weight=sample_weights
            )

        else:

            pipeline.fit(
                X_train,
                y_train
            )

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
            name
        )

        results.append(metrics)
        trained_models[name] = pipeline

        print(f"{name} completed.")

        for metric, value in metrics.items():

            if metric != "Model":
                print(f"{metric}: {value:.4f}")

    return results, trained_models


def save_results(results, trained_models, X_test, y_test):

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    results_df = pd.DataFrame(results)

    # Choose the model with the highest macro F1-score.
    best_index = results_df["Macro_F1"].idxmax()

    best_model_name = results_df.loc[
        best_index, "Model"
    ]

    best_model = trained_models[best_model_name]

    # Save the selected model.
    joblib.dump(best_model, MODEL_PATH)

    # Save model comparison.
    results_df.to_csv(
        METRICS_PATH,
        index=False
    )

    # Convert encoded predictions back to text.
    encoded_predictions = best_model.predict(
        X_test
    ).astype(int)

    predictions = [
        INVERSE_MAPPING[value]
        for value in encoded_predictions
    ]

    actual_labels = [
        INVERSE_MAPPING[value]
        for value in y_test
    ]

    # Classification report.
    report = classification_report(
        actual_labels,
        predictions,
        labels=RISK_CLASSES,
        zero_division=0
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Confusion matrix.
    matrix = confusion_matrix(
        actual_labels,
        predictions,
        labels=RISK_CLASSES
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=RISK_CLASSES,
        columns=RISK_CLASSES
    )

    matrix_df.to_csv(CONFUSION_PATH)

    print("\nMODEL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("\nCONFUSION MATRIX")
    print(matrix_df)

    print("\nBEST MODEL:", best_model_name)

    print("\nALL OUTPUT FILES SAVED SUCCESSFULLY.")

    return best_model_name


def main():

    print("=" * 60)
    print("RAILWAY RISK CLASSIFICATION")
    print("=" * 60)

    df = load_data()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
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

    best_model = save_results(
        results,
        trained_models,
        X_test,
        y_test
    )

    print("\nSELECTED MODEL:", best_model)

    print("\nRISK CLASSIFICATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

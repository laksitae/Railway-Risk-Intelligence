
import os
import pandas as pd
import numpy as np


INPUT_PATH = (
    "dataset/processed/railway_infrastructure_cleaned.csv"
)

OUTPUT_PATH = (
    "dataset/processed/railway_features.csv"
)


def load_dataset():
    """Load the cleaned railway dataset."""

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run preprocessing first."
        )

    dataset = pd.read_csv(INPUT_PATH)

    print("Cleaned dataset loaded:", dataset.shape)

    return dataset


def create_features(dataset):
    """Create additional railway infrastructure features."""

    dataset = dataset.copy()

    # 1. Traffic and infrastructure age interaction.
    dataset["age_traffic_interaction"] = (
        dataset["track_age"] *
        dataset["traffic_density"]
    )

    # 2. Environmental stress indicator.
    dataset["environmental_stress"] = (
        dataset["temperature"] * 0.4 +
        dataset["rainfall"] * 0.6
    )

    # 3. Infrastructure condition indicator.
    dataset["infrastructure_condition"] = (
        dataset["vibration_level"] * 0.35 +
        dataset["track_deformation"] * 0.35 +
        dataset["corrosion_level"] * 0.30
    )

    # 4. Maintenance gap indicator.
    dataset["maintenance_gap"] = (
        dataset["inspection_interval"] /
        (dataset["maintenance_frequency"] + 1)
    )

    # 5. Heavy traffic indicator.
    dataset["heavy_traffic"] = (
        dataset["traffic_density"] >= 350
    ).astype(int)

    # 6. Older track indicator.
    dataset["older_track"] = (
        dataset["track_age"] >= 30
    ).astype(int)

    # 7. High axle load indicator.
    dataset["high_axle_load"] = (
        dataset["axle_load"] >= 25
    ).astype(int)

    # 8. Combined infrastructure stress.
    dataset["combined_stress"] = (
        dataset["environmental_stress"] +
        dataset["infrastructure_condition"]
    )

    # 9. Traffic-adjusted maintenance indicator.
    dataset["traffic_maintenance_pressure"] = (
        dataset["traffic_density"] /
        (dataset["maintenance_frequency"] + 1)
    )

    # 10. Track age category.
    dataset["track_age_group"] = pd.cut(
        dataset["track_age"],
        bins=[0, 10, 20, 30, 40, 50],
        labels=[
            "Very New",
            "New",
            "Moderate",
            "Old",
            "Very Old"
        ],
        include_lowest=True
    )

    print("\nFeature engineering completed.")

    return dataset


def validate_features(dataset):

    new_features = [
        "age_traffic_interaction",
        "environmental_stress",
        "infrastructure_condition",
        "maintenance_gap",
        "heavy_traffic",
        "older_track",
        "high_axle_load",
        "combined_stress",
        "traffic_maintenance_pressure",
        "track_age_group"
    ]

    missing = [
        feature for feature in new_features
        if feature not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"Feature validation failed: {missing}"
        )

    if dataset[new_features].isnull().any().any():
        raise ValueError(
            "Missing values detected in engineered features."
        )

    print("All engineered features validated successfully.")


def save_features(dataset):

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    dataset.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nFeature dataset saved successfully!")
    print("Location:", OUTPUT_PATH)


def main():

    print("=" * 55)
    print("RAILWAY FEATURE ENGINEERING")
    print("=" * 55)

    dataset = load_dataset()

    feature_dataset = create_features(dataset)

    validate_features(feature_dataset)

    save_features(feature_dataset)

    print("\nFEATURE ENGINEERING SUMMARY")
    print("Original columns: 14")
    print("New features: 10")
    print("Final columns:", feature_dataset.shape[1])

    print("\nNew feature preview:")
    print(
        feature_dataset[
            [
                "track_id",
                "age_traffic_interaction",
                "environmental_stress",
                "infrastructure_condition",
                "maintenance_gap",
                "combined_stress"
            ]
        ].head()
    )

    print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

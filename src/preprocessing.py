
import os
import pandas as pd


RAW_DATA_PATH = "dataset/raw/railway_infrastructure.csv"

PROCESSED_DATA_PATH = (
    "dataset/processed/railway_infrastructure_cleaned.csv"
)


REQUIRED_COLUMNS = [
    "track_id",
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
    "deterioration_score",
    "risk_category",
    "maintenance_priority"
]


def load_dataset():
    """Load the raw railway infrastructure dataset."""

    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    dataset = pd.read_csv(RAW_DATA_PATH)

    print("Dataset loaded successfully!")
    print("Original shape:", dataset.shape)

    return dataset


def validate_dataset(dataset):
    """Check required columns and data validity."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if dataset["track_id"].duplicated().any():
        raise ValueError("Duplicate track IDs detected.")

    if not dataset["deterioration_score"].between(
        0, 100
    ).all():
        raise ValueError(
            "Invalid deterioration scores detected."
        )

    print("\nDataset validation completed successfully.")


def clean_dataset(dataset):
    """Clean missing values and duplicate records."""

    dataset = dataset.copy()

    print("\nMISSING VALUES BEFORE CLEANING")
    print(dataset.isnull().sum())

    # Remove duplicate records.
    dataset = dataset.drop_duplicates()

    # Fill missing numeric values with median.
    numeric_columns = dataset.select_dtypes(
        include=["number"]
    ).columns

    for column in numeric_columns:
        dataset[column] = dataset[column].fillna(
            dataset[column].median()
        )

    # Fill missing categorical values with mode.
    categorical_columns = dataset.select_dtypes(
        include=["object"]
    ).columns

    for column in categorical_columns:
        if dataset[column].isnull().any():
            mode_values = dataset[column].mode()

            if not mode_values.empty:
                dataset[column] = dataset[column].fillna(
                    mode_values.iloc[0]
                )

    print("\nMISSING VALUES AFTER CLEANING")
    print(dataset.isnull().sum())

    return dataset


def save_processed_dataset(dataset):
    """Save the cleaned dataset."""

    os.makedirs(
        os.path.dirname(PROCESSED_DATA_PATH),
        exist_ok=True
    )

    dataset.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print("\nProcessed dataset saved successfully!")
    print("Location:", PROCESSED_DATA_PATH)


def main():

    print("=" * 50)
    print("RAILWAY DATA PREPROCESSING")
    print("=" * 50)

    dataset = load_dataset()

    validate_dataset(dataset)

    cleaned_dataset = clean_dataset(dataset)

    validate_dataset(cleaned_dataset)

    save_processed_dataset(cleaned_dataset)

    print("\nFINAL DATASET INFORMATION")
    print("Shape:", cleaned_dataset.shape)
    print("\nFirst five records:")
    print(cleaned_dataset.head())

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()


import os
import numpy as np
import pandas as pd


def generate_railway_dataset(
    number_of_records=5000,
    random_state=42
):
    """
    Generate synthetic railway infrastructure
    inspection data for predictive analytics.

    This dataset is simulated and is not actual
    railway inspection data.
    """

    np.random.seed(random_state)

    track_ids = [
        f"TRK-{i:05d}"
        for i in range(1, number_of_records + 1)
    ]

    track_age = np.random.randint(
        1, 51, number_of_records
    )

    traffic_density = np.random.randint(
        10, 501, number_of_records
    )

    axle_load = np.random.uniform(
        15, 30, number_of_records
    )

    temperature = np.random.uniform(
        15, 50, number_of_records
    )

    rainfall = np.random.uniform(
        0, 250, number_of_records
    )

    vibration_level = np.random.uniform(
        0.1, 10, number_of_records
    )

    track_deformation = np.random.uniform(
        0.1, 12, number_of_records
    )

    corrosion_level = np.random.uniform(
        0, 10, number_of_records
    )

    maintenance_frequency = np.random.randint(
        0, 13, number_of_records
    )

    inspection_interval = np.random.randint(
        1, 25, number_of_records
    )

    # Calculate a simulated deterioration score.
    deterioration_score = (
        track_age * 0.35
        + traffic_density * 0.035
        + axle_load * 0.8
        + temperature * 0.12
        + rainfall * 0.025
        + vibration_level * 1.5
        + track_deformation * 1.8
        + corrosion_level * 1.2
        - maintenance_frequency * 1.5
        + inspection_interval * 0.6
        + np.random.normal(0, 5, number_of_records)
    )

    deterioration_score = np.clip(
        deterioration_score, 0, 100
    )

    # Simulated risk categories.
    risk_category = np.select(
        [
            deterioration_score < 35,
            deterioration_score < 60,
            deterioration_score < 80
        ],
        [
            "Low",
            "Medium",
            "High"
        ],
        default="Critical"
    )

    # Simulated maintenance urgency.
    maintenance_priority = np.select(
        [
            deterioration_score >= 80,
            deterioration_score >= 60,
            deterioration_score >= 35
        ],
        [
            "Immediate Review",
            "High Priority",
            "Scheduled Review"
        ],
        default="Routine Monitoring"
    )

    dataset = pd.DataFrame({
        "track_id": track_ids,
        "track_age": track_age,
        "traffic_density": traffic_density,
        "axle_load": axle_load,
        "temperature": temperature,
        "rainfall": rainfall,
        "vibration_level": vibration_level,
        "track_deformation": track_deformation,
        "corrosion_level": corrosion_level,
        "maintenance_frequency": maintenance_frequency,
        "inspection_interval": inspection_interval,
        "deterioration_score": deterioration_score,
        "risk_category": risk_category,
        "maintenance_priority": maintenance_priority
    })

    return dataset


def save_dataset(dataset):

    output_directory = "dataset/raw"

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    output_path = os.path.join(
        output_directory,
        "railway_infrastructure.csv"
    )

    dataset.to_csv(
        output_path,
        index=False
    )

    print("\nDataset successfully generated!")
    print(f"Saved at: {output_path}")

    return output_path


if __name__ == "__main__":

    railway_data = generate_railway_dataset()

    save_dataset(railway_data)

    print("\nDATASET INFORMATION")
    print("==============================")

    print("Total records:", len(railway_data))

    print("\nFirst five records:")
    print(railway_data.head())

    print("\nRisk category distribution:")
    print(railway_data["risk_category"].value_counts())

    print("\nDataset statistics:")
    print(railway_data.describe())

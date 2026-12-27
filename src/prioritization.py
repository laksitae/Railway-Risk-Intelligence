
import os
import pandas as pd
import numpy as np


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

RISK_PATH = "dataset/processed/railway_risk_scores.csv"

ANOMALY_PATH = "dataset/processed/railway_anomalies.csv"

OUTPUT_PATH = "dataset/processed/maintenance_priority_list.csv"

SUMMARY_PATH = "reports/maintenance_priority_summary.csv"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not os.path.exists(RISK_PATH):
        raise FileNotFoundError(
            f"Risk scores not found: {RISK_PATH}"
        )

    if not os.path.exists(ANOMALY_PATH):
        raise FileNotFoundError(
            f"Anomaly results not found: {ANOMALY_PATH}"
        )

    risk_data = pd.read_csv(RISK_PATH)
    anomaly_data = pd.read_csv(ANOMALY_PATH)

    required_risk = [
        "track_id",
        "predicted_deterioration_score",
        "predicted_risk_category",
        "final_risk_score",
        "risk_score_band"
    ]

    required_anomaly = [
        "track_id",
        "anomaly_status",
        "anomaly_score"
    ]

    for column in required_risk:
        if column not in risk_data.columns:
            raise ValueError(
                f"Missing risk column: {column}"
            )

    for column in required_anomaly:
        if column not in anomaly_data.columns:
            raise ValueError(
                f"Missing anomaly column: {column}"
            )

    if risk_data["track_id"].duplicated().any():
        raise ValueError("Duplicate track IDs in risk data.")

    if anomaly_data["track_id"].duplicated().any():
        raise ValueError("Duplicate track IDs in anomaly data.")

    if risk_data["track_id"].isnull().any():
        raise ValueError("Missing track IDs in risk data.")

    if anomaly_data["track_id"].isnull().any():
        raise ValueError("Missing track IDs in anomaly data.")

    return risk_data, anomaly_data


# --------------------------------------------------
# COMBINE RISK AND ANOMALY RESULTS
# --------------------------------------------------

def combine_results(risk_data, anomaly_data):

    results = pd.merge(
        risk_data,
        anomaly_data[
            [
                "track_id",
                "anomaly_status",
                "anomaly_score"
            ]
        ],
        on="track_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if not (results["_merge"] == "both").all():
        raise ValueError(
            "Some track IDs do not match between datasets."
        )

    results = results.drop(columns=["_merge"])

    if results["final_risk_score"].isnull().any():
        raise ValueError("Missing risk scores detected.")

    if not results["final_risk_score"].between(0, 100).all():
        raise ValueError("Risk scores must be between 0 and 100.")

    return results


# --------------------------------------------------
# CALCULATE PRIORITIZATION SCORE
# --------------------------------------------------

def calculate_priority(results):

    print("\nCALCULATING MAINTENANCE PRIORITIES")
    print("=" * 50)

    results["anomaly_indicator"] = (
        results["anomaly_status"] == "Anomaly"
    ).astype(int)

    # Project-defined anomaly adjustment.
    results["maintenance_priority_score"] = np.minimum(
        100,
        results["final_risk_score"]
        + 5 * results["anomaly_indicator"]
    )

    results["maintenance_priority_score"] = (
        results["maintenance_priority_score"].round(2)
    )

    # Assign priority levels.
    def assign_priority(score):

        if score >= 85:
            return "Immediate"

        elif score >= 70:
            return "Very High"

        elif score >= 50:
            return "High"

        else:
            return "Planned"

    results["maintenance_priority"] = (
        results["maintenance_priority_score"]
        .apply(assign_priority)
    )

    # Add high-level inspection recommendations.
    recommendations = {
        "Immediate": (
            "Prompt qualified engineering inspection "
            "and maintenance assessment"
        ),

        "Very High": (
            "Prioritize detailed engineering inspection "
            "and maintenance review"
        ),

        "High": (
            "Schedule an engineering inspection "
            "and review maintenance requirements"
        ),

        "Planned": (
            "Continue routine monitoring and "
            "scheduled inspection"
        )
    }

    results["recommended_action"] = (
        results["maintenance_priority"]
        .map(recommendations)
    )

    # Rank tracks from highest to lowest priority.
    results = results.sort_values(
        by=[
            "maintenance_priority_score",
            "final_risk_score"
        ],
        ascending=[False, False]
    ).reset_index(drop=True)

    results.insert(
        0,
        "priority_rank",
        range(1, len(results) + 1)
    )

    return results


# --------------------------------------------------
# GENERATE PRIORITY SUMMARY
# --------------------------------------------------

def generate_summary(results):

    priority_order = [
        "Immediate",
        "Very High",
        "High",
        "Planned"
    ]

    summary = (
        results.groupby("maintenance_priority")
        .agg(
            track_count=("track_id", "count"),
            average_priority_score=(
                "maintenance_priority_score", "mean"
            ),
            maximum_priority_score=(
                "maintenance_priority_score", "max"
            ),
            anomaly_count=("anomaly_indicator", "sum")
        )
        .reindex(priority_order, fill_value=0)
        .reset_index()
    )

    summary[
        [
            "average_priority_score",
            "maximum_priority_score"
        ]
    ] = summary[
        [
            "average_priority_score",
            "maximum_priority_score"
        ]
    ].round(2)

    return summary


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(results, summary):

    os.makedirs("dataset/processed", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    print("\nOUTPUT FILES SAVED")
    print("=" * 50)
    print(OUTPUT_PATH)
    print(SUMMARY_PATH)


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nRAILWAY MAINTENANCE PRIORITIZATION")
    print("=" * 60)

    risk_data, anomaly_data = load_data()

    print("Risk records:", len(risk_data))
    print("Anomaly records:", len(anomaly_data))

    results = combine_results(
        risk_data,
        anomaly_data
    )

    results = calculate_priority(results)

    summary = generate_summary(results)

    save_outputs(results, summary)

    print("\nMAINTENANCE PRIORITY SUMMARY")
    print("=" * 60)
    print(summary.to_string(index=False))

    print("\nTOP 10 PRIORITY TRACKS")
    print("=" * 60)

    print(
        results[
            [
                "priority_rank",
                "track_id",
                "final_risk_score",
                "anomaly_status",
                "maintenance_priority_score",
                "maintenance_priority"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nTOTAL TRACKS:", len(results))

    print("\nPHASE 10 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

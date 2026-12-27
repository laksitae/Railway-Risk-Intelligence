
import pandas as pd
from pathlib import Path

# PROJECT PATHS
ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT_DIR / "dataset" / "processed" / "maintenance_priority_list.csv"
OUTPUT_DIR = ROOT_DIR / "dataset" / "processed"
REPORT_DIR = ROOT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# SIMULATION CONFIGURATION
MAINTENANCE_BUDGET = 500000
UNIT = 10000


def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required = [
        "track_id",
        "maintenance_priority_score",
        "maintenance_priority"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df["track_id"].duplicated().any():
        raise ValueError("Duplicate track IDs found.")

    return df.copy()


def estimate_cost(df):

    cost_mapping = {
        "Immediate": 100000,
        "Very High": 80000,
        "High": 60000,
        "Planned": 40000
    }

    df["estimated_maintenance_cost"] = (
        df["maintenance_priority"].map(cost_mapping)
    )

    if df["estimated_maintenance_cost"].isna().any():
        raise ValueError("Unknown maintenance priority found.")

    return df


def optimize_maintenance(df):

    records = df.to_dict("records")

    budget_units = MAINTENANCE_BUDGET // UNIT
    n = len(records)

    # Dynamic programming table
    dp = [
        [0.0] * (budget_units + 1)
        for _ in range(n + 1)
    ]

    for i in range(1, n + 1):

        cost = int(
            records[i - 1]["estimated_maintenance_cost"]
        ) // UNIT

        value = float(
            records[i - 1]["maintenance_priority_score"]
        )

        for b in range(budget_units + 1):

            dp[i][b] = dp[i - 1][b]

            if cost <= b:

                candidate = dp[i - 1][b - cost] + value

                dp[i][b] = max(
                    dp[i][b],
                    candidate
                )

    # Recover selected records
    selected = []
    remaining_budget = budget_units

    for i in range(n, 0, -1):

        if dp[i][remaining_budget] > dp[i - 1][remaining_budget]:

            selected.append(records[i - 1])

            remaining_budget -= (
                int(records[i - 1]["estimated_maintenance_cost"])
                // UNIT
            )

    return pd.DataFrame(selected)


def main():

    print("\nMAINTENANCE OPTIMIZATION")
    print("=" * 45)

    df = load_data()
    df = estimate_cost(df)

    print("Total candidate track sections:", len(df))
    print("Available simulated budget:", f"₹{MAINTENANCE_BUDGET:,}")

    optimized_df = optimize_maintenance(df)

    if optimized_df.empty:
        raise RuntimeError("No maintenance candidates selected.")

    total_cost = int(
        optimized_df["estimated_maintenance_cost"].sum()
    )

    remaining_budget = MAINTENANCE_BUDGET - total_cost

    optimized_df = optimized_df.sort_values(
        by="maintenance_priority_score",
        ascending=False
    )

    output_file = OUTPUT_DIR / "optimized_maintenance_plan.csv"
    summary_file = REPORT_DIR / "maintenance_optimization_summary.csv"

    optimized_df.to_csv(output_file, index=False)

    summary = pd.DataFrame([{
        "total_candidates": len(df),
        "selected_sections": len(optimized_df),
        "available_budget": MAINTENANCE_BUDGET,
        "total_estimated_cost": total_cost,
        "remaining_budget": remaining_budget,
        "total_priority_value": optimized_df[
            "maintenance_priority_score"
        ].sum()
    }])

    summary.to_csv(summary_file, index=False)

    print("\nOPTIMIZATION RESULTS")
    print("=" * 45)

    print("Selected sections:", len(optimized_df))
    print("Estimated total cost:", f"₹{total_cost:,}")
    print("Remaining budget:", f"₹{remaining_budget:,}")

    print("\nSelected priority distribution:")
    print(optimized_df["maintenance_priority"].value_counts())

    print("\nTop 10 selected track sections:")

    print(
        optimized_df[
            [
                "track_id",
                "maintenance_priority_score",
                "maintenance_priority",
                "estimated_maintenance_cost"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nGenerated files:")
    print(output_file)
    print(summary_file)

    print("\nPhase 11 completed successfully.")


if __name__ == "__main__":
    main()

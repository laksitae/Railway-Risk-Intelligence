
import sqlite3
import pandas as pd
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATABASE_FILE = ROOT_DIR / "database" / "railway_risk.db"
SCHEMA_FILE = ROOT_DIR / "database" / "schema.sql"

PROCESSED_DIR = ROOT_DIR / "dataset" / "processed"


def get_connection():

    connection = sqlite3.connect(DATABASE_FILE)

    # Enable foreign key validation
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def create_database():

    if not SCHEMA_FILE.exists():
        raise FileNotFoundError("Database schema file not found.")

    with get_connection() as connection:

        with open(SCHEMA_FILE, "r", encoding="utf-8") as file:
            schema = file.read()

        connection.executescript(schema)

    print("Database and tables created successfully.")


def import_csv(table_name, file_name):

    file_path = PROCESSED_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    df = pd.read_csv(file_path)

    with get_connection() as connection:

        df.to_sql(
            table_name,
            connection,
            if_exists="replace",
            index=False
        )

    print(f"{table_name}: {len(df)} records imported.")


def show_database_summary():

    with get_connection() as connection:

        cursor = connection.cursor()

        tables = [
            "railway_tracks",
            "maintenance_records",
            "optimization_records"
        ]

        print("\nDATABASE SUMMARY")
        print("=" * 40)

        for table in tables:

            cursor.execute(
                f"SELECT COUNT(*) FROM {table}"
            )

            count = cursor.fetchone()[0]

            print(f"{table}: {count} records")


def main():

    print("\nRAILWAY DATABASE INTEGRATION")
    print("=" * 40)

    create_database()

    # Import main track and risk information
    import_csv(
        "railway_tracks",
        "railway_risk_scores.csv"
    )

    # Import anomaly and prioritization information
    import_csv(
        "maintenance_records",
        "maintenance_priority_list.csv"
    )

    # Import optimized maintenance plan
    import_csv(
        "optimization_records",
        "optimized_maintenance_plan.csv"
    )

    show_database_summary()

    print("\nPhase 12 database integration completed.")


if __name__ == "__main__":
    main()

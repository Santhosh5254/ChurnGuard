
from pathlib import Path
import sqlite3
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
DATABASE = ROOT / "data" / "tataplay.db"

# Load clean CSV files
subscribers = pd.read_csv(CLEAN / "subscribers.csv")
recharges = pd.read_csv(CLEAN / "recharges.csv")
plans = pd.read_csv(CLEAN / "plans.csv")

# Connect to SQLite database
connection = sqlite3.connect(DATABASE)

# Write DataFrames into SQLite tables
plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

# Verify table row counts
print("DATABASE VERIFICATION")

for table in ["plans", "subscribers", "recharges"]:
    result = pd.read_sql_query(
        f"SELECT COUNT(*) AS total_rows FROM {table}",
        connection
    )

    print(f"{table}: {result.iloc[0]['total_rows']} rows")

connection.close()

print("\nDatabase created at:", DATABASE)


from pathlib import Path
import re
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATABASE = ROOT / "data" / "tataplay.db"
SQL_FILE = ROOT / "sql" / "queries.sql"
CLEAN = ROOT / "data" / "clean"

# Read SQL file and extract the four queries
sql_text = SQL_FILE.read_text(encoding="utf-8")

queries = {}

matches = re.findall(
    r"-- QUERY_(\d+)\s*(.*?);",
    sql_text,
    flags=re.DOTALL
)

for number, query in matches:
    queries[int(number)] = query.strip()

connection = sqlite3.connect(DATABASE)

# Q1
print("\n========== QUERY 1 ==========")
q1 = pd.read_sql_query(queries[1], connection)
print(q1.to_string(index=False))

# Verify Q1 using pandas groupby
print("\nQ1 verification using pandas groupby:")

subscribers = pd.read_csv(CLEAN / "subscribers.csv")
recharges = pd.read_csv(CLEAN / "recharges.csv")
plans = pd.read_csv(CLEAN / "plans.csv")

successful = recharges[recharges["status"] == "success"]

merged = successful.merge(
    subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id"
)

merged = merged.merge(
    plans[["plan_id", "plan_name"]],
    on="plan_id"
)

grouped = merged.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    average_recharge=("amount_inr", "mean"),
    unique_subscribers=("subscriber_id", "nunique")
).reset_index()

print(grouped.to_string(index=False))

# Q2
print("\n========== QUERY 2 ==========")
q2 = pd.read_sql_query(queries[2], connection)
print(q2.to_string(index=False))
print("\nSubscribers with no successful recharge:", len(q2))
print("Among them, tenure_months = 0:", (q2["tenure_months"] == 0).sum())

# Q3
print("\n========== QUERY 3 ==========")
q3 = pd.read_sql_query(queries[3], connection)

print("\nNumber of subscribers with RANK() = 1 in each city:")
print(
    q3[q3["rank_position"] == 1]
    .groupby("city")
    .size()
    .to_string()
)

print("\nNumber of subscribers with ROW_NUMBER() = 1 in each city:")
print(
    q3[q3["row_number_position"] == 1]
    .groupby("city")
    .size()
    .to_string()
)

print("\nFirst four subscribers in Kolkata:")
print(
    q3[q3["city"] == "Kolkata"]
    .head(4)
    .to_string(index=False)
)

# Q4
print("\n========== QUERY 4 ==========")
q4 = pd.read_sql_query(queries[4], connection)
print(q4.to_string(index=False))

connection.close()


from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

CLEAN.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load raw datasets
# --------------------------------------------------

subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")
plans = pd.read_csv(RAW / "plans.csv")

print("Raw dataset counts:")
print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))
print("Plans:", len(plans))


# --------------------------------------------------
# 2. Clean subscribers
# --------------------------------------------------

# Remove exact duplicate rows
duplicate_subscribers = subscribers.duplicated().sum()
subscribers = subscribers.drop_duplicates().copy()

print("\nDuplicate subscriber rows removed:", duplicate_subscribers)

# Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# Correct title casing for Bengaluru
subscribers["city"] = subscribers["city"].replace(
    {"Bengaluru": "Bengaluru"}
)

# Standardise auto_renew
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert age to numeric
subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

# Values outside 10-100 become missing
invalid_age_count = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
).sum()

subscribers.loc[
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100),
    "age"
] = pd.NA

print("Invalid ages converted to missing:", invalid_age_count)

# Do not fill missing age, payment_mode or next_cycle_recharge_inr.


# --------------------------------------------------
# 3. Clean recharges
# --------------------------------------------------

# Remove exact duplicate recharge rows
duplicate_recharges = recharges.duplicated().sum()
recharges = recharges.drop_duplicates().copy()

print("\nDuplicate recharge rows removed:", duplicate_recharges)

# Remove rows whose subscriber does not exist
valid_subscriber_ids = set(subscribers["subscriber_id"])

orphan_mask = ~recharges["subscriber_id"].isin(
    valid_subscriber_ids
)

orphan_count = orphan_mask.sum()
recharges = recharges.loc[~orphan_mask].copy()

print("Recharge rows with unknown subscribers removed:", orphan_count)

# Lowercase status
recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Rebuild invalid amounts from subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amount_mask = recharges["amount_inr"].isna()

rebuilt_count = invalid_amount_mask.sum()

recharges.loc[invalid_amount_mask, "amount_inr"] = (
    recharges.loc[invalid_amount_mask, "subscriber_id"]
    .map(monthly_amounts)
)

print("Recharge amounts rebuilt:", rebuilt_count)

# Parse recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="raise"
)


# --------------------------------------------------
# 4. Save clean datasets
# --------------------------------------------------

subscribers.to_csv(
    CLEAN / "subscribers.csv",
    index=False
)

recharges.to_csv(
    CLEAN / "recharges.csv",
    index=False
)

# Plans are copied unchanged
plans.to_csv(
    CLEAN / "plans.csv",
    index=False
)


# --------------------------------------------------
# 5. Display cleaning results
# --------------------------------------------------

print("\nCLEANING RESULTS")

print("Subscribers remaining:", len(subscribers))
print("Recharges remaining:", len(recharges))
print("Plans remaining:", len(plans))

print("\nCity counts:")
print(subscribers["city"].value_counts())

print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing values in subscribers:")
print(subscribers.isna().sum())

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

print(
    "\nTotal successful recharge amount:",
    recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nClean datasets saved in data/clean/")

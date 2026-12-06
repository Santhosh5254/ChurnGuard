
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load raw datasets
subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")


def audit_table(df, table_name):
    print(f"\n{'=' * 60}")
    print(f"{table_name.upper()} AUDIT")
    print(f"{'=' * 60}")

    print("\nShape:", df.shape)

    print("\nColumn-wise audit:")
    report = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().sum() / len(df) * 100
        ).round(2)
    })

    print(report.to_string())

    print("\nExact duplicate rows:", df.duplicated().sum())

    return report


# Audit both tables
sub_report = audit_table(subscribers, "Subscribers")
recharge_report = audit_table(recharges, "Recharges")


# --------------------------------------------------
# Reference checks: subscribers
# --------------------------------------------------

print("\nSUBSCRIBER REFERENCE CHECKS")

print("Rows:", len(subscribers))
print("Exact duplicate rows:", subscribers.duplicated().sum())
print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Blank age:", subscribers["age"].isna().sum())

age_numeric = pd.to_numeric(subscribers["age"], errors="coerce")

print(
    "Age values outside 10-100:",
    ((age_numeric < 10) | (age_numeric > 100)).sum()
)

print("Blank payment mode:", subscribers["payment_mode"].isna().sum())
print("Distinct raw city spellings:", subscribers["city"].nunique())
print("Distinct raw auto-renew spellings:", subscribers["auto_renew"].nunique())
print(
    "Blank next-cycle recharge:",
    subscribers["next_cycle_recharge_inr"].isna().sum()
)


# --------------------------------------------------
# Reference checks: recharges
# --------------------------------------------------

print("\nRECHARGE REFERENCE CHECKS")

print("Rows:", len(recharges))
print("Exact duplicate rows:", recharges.duplicated().sum())
print("Distinct recharge IDs:", recharges["recharge_id"].nunique())

amount_numeric = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

print(
    "Amounts that are not plain numbers:",
    amount_numeric.isna().sum()
)

print("Distinct raw status spellings:", recharges["status"].nunique())

subscriber_ids = set(subscribers["subscriber_id"])

orphan_count = (
    ~recharges["subscriber_id"].isin(subscriber_ids)
).sum()

print("Recharge rows with unknown subscriber:", orphan_count)


# --------------------------------------------------
# Save audit report
# --------------------------------------------------

with open(OUTPUT / "audit_report.txt", "w", encoding="utf-8") as file:
    file.write("SUBSCRIBERS AUDIT\n")
    file.write(f"Shape: {subscribers.shape}\n")
    file.write(sub_report.to_string())
    file.write("\n\nRECHARGES AUDIT\n")
    file.write(f"Shape: {recharges.shape}\n")
    file.write(recharge_report.to_string())

print("\nAudit report saved to outputs/audit_report.txt")

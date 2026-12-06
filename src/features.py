
import pandas as pd


SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")

TARGET = "churned"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


def build_model_data(subscribers, recharges):
    """Build subscriber features using the Part B calculations."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Convert target to numeric, if it exists
    if TARGET in subscribers.columns:
        subscribers[TARGET] = pd.to_numeric(
            subscribers[TARGET],
            errors="raise"
        ).astype(int)

    # Convert recharge dates
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    # Standardize recharge status
    recharges["status"] = (
        recharges["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Use only the six-month observation window
    recent_recharges = recharges[
        (recharges["recharge_date"] >= WINDOW_START)
        & (recharges["recharge_date"] <= SNAPSHOT_DATE)
    ].copy()

    # Count successful and failed recharges
    recharge_counts = (
        recent_recharges[
            recent_recharges["status"].isin(["success", "failed"])
        ]
        .pivot_table(
            index="subscriber_id",
            columns="status",
            values="recharge_id",
            aggfunc="count",
            fill_value=0
        )
    )

    # Ensure both columns exist
    for status in ["success", "failed"]:
        if status not in recharge_counts.columns:
            recharge_counts[status] = 0

    recharge_counts = recharge_counts.rename(
        columns={
            "success": "n_success_6m",
            "failed": "n_failed_6m"
        }
    )

    recharge_counts = recharge_counts[
        ["n_success_6m", "n_failed_6m"]
    ]

    # Find the last successful recharge date
    last_success = (
        recent_recharges[
            recent_recharges["status"] == "success"
        ]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Calculate recency
    recency = (
        SNAPSHOT_DATE - last_success
    ).dt.days.rename("recency_days")

    # Merge recharge features into subscriber data
    model_data = subscribers.merge(
        recharge_counts,
        on="subscriber_id",
        how="left"
    )

    model_data = model_data.merge(
        recency,
        on="subscriber_id",
        how="left"
    )

    # Missing recharge counts become zero
    model_data["n_success_6m"] = (
        model_data["n_success_6m"].fillna(0).astype(int)
    )

    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"].fillna(0).astype(int)
    )

    # Missing recency remains missing
    return model_data

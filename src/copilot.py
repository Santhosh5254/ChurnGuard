
import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from features import (
    build_model_data,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from llm_client import call_llm
import policy_rag


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATABASE = ROOT / "data" / "tataplay.db"
OUTPUTS = ROOT / "outputs"

PRIORITY_FILE = OUTPUTS / "retention_priority.csv"
SEGMENTS_FILE = OUTPUTS / "segments.csv"
MODEL_FILE = OUTPUTS / "churn_model.joblib"
BRIEFS_FILE = OUTPUTS / "retention_briefs.jsonl"


# --------------------------------------------------
# 2. PYDANTIC MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. LOAD SAVED DATA AND MODEL
# --------------------------------------------------

model = joblib.load(MODEL_FILE)

priority_data = pd.read_csv(PRIORITY_FILE)
segments = pd.read_csv(SEGMENTS_FILE)


# --------------------------------------------------
# 4. FETCH SUBSCRIBER DATA FROM SQLITE
# --------------------------------------------------

def fetch_subscriber_data(subscriber_id):

    connection = sqlite3.connect(DATABASE)

    try:
        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

    finally:
        connection.close()

    if subscriber.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return subscriber, recharges


# --------------------------------------------------
# 5. RESCORE SUBSCRIBER USING SHARED FEATURES
# --------------------------------------------------

def rescore_subscriber(subscriber_id):

    subscriber, recharges = fetch_subscriber_data(subscriber_id)

    # Use exactly the same feature engineering as Part B.
    model_data = build_model_data(subscriber, recharges)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = model_data[feature_columns].copy()

    # Convert SQL NULL / Python None values into np.nan.
    X = X.replace({None: np.nan})

    probability = model.predict_proba(X)[0, 1]

    return float(probability), model_data.iloc[0]


# --------------------------------------------------
# 6. DETERMINE RISK BAND
# --------------------------------------------------

def get_risk_band(probability):

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 7. RETRIEVE RELEVANT POLICY CONTEXT
# --------------------------------------------------

def retrieve_policy_context(risk_band, tenure_months, failed_recharges):

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {int(tenure_months)} months tenure and "
        f"{int(failed_recharges)} failed recharges"
    )

    results = policy_rag.retrieve(query, k=3)

    context_parts = []
    sources = []

    for result in results:

        source = result["source"]
        text = result["text"]

        context_parts.append(
            f"[{source}]\n{text}"
        )

        sources.append(source)

    context = "\n\n".join(context_parts)

    return context, sources


# --------------------------------------------------
# 8. GENERATE RETENTION BRIEF
# --------------------------------------------------

def generate_retention_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    context,
    sources
):

    system_prompt = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Generate a retention brief using the subscriber facts and
the supplied policy context.

Return ONLY valid JSON with these four fields:
subscriber_id, risk_band, recommended_action, policy_source.

Follow these action rules:

1. High risk with at least 3 failed recharges:
   Recommend an auto-renew setup call and grace extension.

2. Otherwise, High risk with tenure of at least 12 months:
   Recommend a 15% loyalty discount.

3. Otherwise, High risk:
   Recommend a free add-on pack for 2 months.

4. Medium or Low risk:
   Recommend no offer.

Use only the supplied policy context.
Do not invent policies or offers.

The policy_source must be the exact filename of a
relevant supplied policy document.
"""

    user_prompt = f"""
SUBSCRIBER FACTS:

subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {int(tenure_months)}
failed_recharges_6m: {int(failed_recharges)}

AVAILABLE POLICY SOURCES:
{", ".join(sources)}

POLICY CONTEXT:

{context}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    for attempt in range(1, 4):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            brief = RetentionBrief.model_validate_json(response)

            if brief.subscriber_id != str(subscriber_id):
                raise ValueError("Subscriber ID mismatch")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band mismatch")

            if brief.policy_source not in sources:
                raise ValueError("Invalid policy source")

            return brief, attempt

        except (ValidationError, ValueError) as error:

            if attempt == 3:
                raise

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}. Correct the JSON."
            })


# --------------------------------------------------
# 9. BUILD ONE SUBSCRIBER'S BRIEF
# --------------------------------------------------

def build_brief(priority_row):

    subscriber_id = str(priority_row["subscriber_id"])

    # Rescore using the saved Part B model.
    probability, model_row = rescore_subscriber(subscriber_id)

    original_probability = float(
        priority_row["churn_probability"]
    )

    # Verify that the shared feature pipeline reproduces
    # the saved priority-list probability.
    assert round(probability, 4) == round(original_probability, 4), (
        f"Probability mismatch for {subscriber_id}: "
        f"{probability} vs {original_probability}"
    )

    risk_band = get_risk_band(probability)

    tenure_months = model_row["tenure_months"]

    failed_recharges = model_row["n_failed_6m"]

    # Find subscriber segment.
    segment_row = segments[
        segments["subscriber_id"].astype(str) == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(f"Segment not found: {subscriber_id}")

    segment_name = segment_row.iloc[0]["segment_name"]

    # Retrieve relevant policy chunks.
    context, sources = retrieve_policy_context(
        risk_band,
        tenure_months,
        failed_recharges
    )

    brief, attempts = generate_retention_brief(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        context,
        sources
    )

    return {
        "subscriber_id": subscriber_id,
        "status": "valid",
        "attempts": attempts,
        "segment_name": segment_name,
        "churn_probability": probability,
        "tenure_months": int(tenure_months),
        "failed_recharges": int(failed_recharges),
        "brief": brief.model_dump()
    }


# --------------------------------------------------
# 10. PROCESS ALL 15 PRIORITY SUBSCRIBERS
# --------------------------------------------------

def main():

    policy_rag.build_policy_database()

    results = []

    for _, row in priority_data.iterrows():

        result = build_brief(row)

        results.append(result)

        print(
            result["subscriber_id"],
            result["brief"]["risk_band"],
            result["brief"]["recommended_action"]
        )

    # ADD THE DIAGNOSTIC PRINT HERE
    print("\n========== ACTION RULE VERIFICATION ==========")

    for result in results:
        print(
            result["subscriber_id"],
            "| Risk:", result["brief"]["risk_band"],
            "| Tenure:", result["tenure_months"],
            "| Failed:", result["failed_recharges"],
            "| Action:", result["brief"]["recommended_action"]
        )

    # EXISTING JSONL SAVING CODE
    with open(BRIEFS_FILE, "w", encoding="utf-8") as file:

        for result in results:
            file.write(json.dumps(result) + "\n")

    # EXISTING SUMMARY CODE
    print("\n========== COPILOT RESULTS ==========")


if __name__ == "__main__":
    main()

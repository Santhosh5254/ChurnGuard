
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clean"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

# ============================================================
# STAGE 1: K-MEANS CLUSTERING
# ============================================================

print("\n========== K-MEANS CLUSTERING ==========")

subscribers = pd.read_csv(DATA / "subscribers.csv")

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[CLUSTER_FEATURES]

# Standardise the three clustering features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Evaluate K from 2 to 8
kmeans_results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    kmeans_results.append({
        "K": k,
        "inertia": inertia,
        "silhouette": silhouette
    })

results_df = pd.DataFrame(kmeans_results)

print("\nK-MEANS EVALUATION")
print(results_df.round(3).to_string(index=False))


# ============================================================
# CHOOSE FINAL K
# ============================================================

# Based on the elbow, silhouette scores and business
# interpretability, choose K=4.
CHOSEN_K = 4

print("\nChosen K:", CHOSEN_K)

# Fit final K-means model
kmeans = KMeans(
    n_clusters=CHOSEN_K,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)


# ============================================================
# STAGE 2: SEGMENT PROFILING
# ============================================================

print("\n========== SEGMENT PROFILING ==========")

profile = subscribers.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

print(profile.round(2).to_string(index=False))


# Identify Premium and At-Risk segments
premium_id = profile.loc[
    profile["mean_monthly_recharge"].idxmax(), "segment_id"
]

at_risk_id = profile.loc[
    profile["churn_rate"].idxmax(), "segment_id"
]

print("\nPremium segment ID:", premium_id)
print("At-Risk segment ID:", at_risk_id)


# Give each segment a business name
segment_names = {}

for _, row in profile.iterrows():
    segment_id = int(row["segment_id"])

    if segment_id == at_risk_id:
        name = "At-Risk"
    elif segment_id == premium_id:
        name = "Premium"
    elif row["mean_tenure"] >= profile["mean_tenure"].median():
        name = "Loyal"
    else:
        name = "Regular"

    segment_names[segment_id] = name

subscribers["segment_name"] = subscribers["segment_id"].map(
    segment_names
)

print("\nSEGMENT NAMES")
for segment_id, name in segment_names.items():
    print(segment_id, ":", name)


# ============================================================
# STAGE 3: NEW SUBSCRIBER ASSIGNMENT BY HAND
# ============================================================

print("\n========== NEW SUBSCRIBER ASSIGNMENT ==========")

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

# Scale using the already-fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_cluster = int(np.argmin(distances))

print("\nDistances to centroids:")
for cluster_id, distance in enumerate(distances):
    print(
        f"Cluster {cluster_id}: {distance:.4f}"
    )

print("\nNearest cluster:", nearest_cluster)
print("Segment name:", segment_names[nearest_cluster])

# Confirm using KMeans predict
predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("KMeans.predict result:", predicted_cluster)

assert nearest_cluster == predicted_cluster

print("Manual assignment matches KMeans.predict.")


# ============================================================
# SAVE SEGMENTS
# ============================================================

segments = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments.to_csv(
    OUTPUTS / "segments.csv",
    index=False
)

print("\nSegments saved to:", OUTPUTS / "segments.csv")
print("Number of subscribers:", len(segments))
print("Stage 1 and segmentation completed.")

# ============================================================
# STAGE 2: CORRELATION AND SPEND PREDICTION
# ============================================================

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

print("\n========== CORRELATION ANALYSIS ==========")

CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[CORRELATION_FEATURES].corr()
print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

print("\nFeature pairs with absolute correlation > 0.9:")

for i in range(len(CORRELATION_FEATURES)):
    for j in range(i + 1, len(CORRELATION_FEATURES)):
        feature1 = CORRELATION_FEATURES[i]
        feature2 = CORRELATION_FEATURES[j]
        correlation = correlation_matrix.loc[feature1, feature2]

        if abs(correlation) > 0.9:
            print(f"{feature1} - {feature2}: {correlation:.3f}")


print("\n========== SPEND PREDICTION ==========")

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

TARGET = "next_cycle_recharge_inr"

# Use only subscribers who did not churn.
spend_data = subscribers[subscribers["churned"] == 0].copy()

# Remove rows with missing target or input features.
spend_data = spend_data.dropna(subset=SPEND_FEATURES + [TARGET])

X = spend_data[SPEND_FEATURES]
y = spend_data[TARGET]

print("Rows used:", len(spend_data))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# Linear Regression
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_cv_scores = cross_val_score(
    linear_pipeline, X_train, y_train, cv=5, scoring="r2"
)


# Ridge Regression with alpha tuning
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)
best_ridge_pipeline = ridge_grid.best_estimator_


# Lasso Regression with alpha tuning
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)
best_lasso_pipeline = lasso_grid.best_estimator_


# Evaluate all three models on the same test set.
models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge_pipeline,
    "Lasso": best_lasso_pipeline
}

print("\nSPEND MODEL RESULTS")
print(
    f"{'Model':<20} {'Best alpha':>12} {'CV R2':>10} "
    f"{'Test R2':>10} {'MAE':>10} {'RMSE':>10}"
)

for name, model in models.items():
    predictions = model.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    if name == "Linear Regression":
        alpha_text = "-"
        cv_r2 = linear_cv_scores.mean()
    elif name == "Ridge":
        alpha_text = str(ridge_grid.best_params_["model__alpha"])
        cv_r2 = ridge_grid.best_score_
    else:
        alpha_text = str(lasso_grid.best_params_["model__alpha"])
        cv_r2 = lasso_grid.best_score_

    print(
        f"{name:<20} {alpha_text:>12} {cv_r2:>10.3f} "
        f"{test_r2:>10.3f} {mae:>10.2f} {rmse:>10.2f}"
    )


# Lasso coefficient analysis
print("\n========== LASSO COEFFICIENTS ==========")

lasso_coefficients = best_lasso_pipeline.named_steps["model"].coef_

for feature, coefficient in zip(SPEND_FEATURES, lasso_coefficients):
    print(f"{feature:<30} {coefficient:.6f}")

zero_coefficients = [
    feature
    for feature, coefficient in zip(SPEND_FEATURES, lasso_coefficients)
    if np.isclose(coefficient, 0, atol=1e-8)
]

print("\nFeatures with zero Lasso coefficients:")
print(zero_coefficients)


# ============================================================
# STAGE 3: COEFFICIENT STABILITY
# ============================================================

print("\n========== COEFFICIENT STABILITY ==========")

linear_hours_coefficients = []
ridge_hours_coefficients = []

hours_index = SPEND_FEATURES.index("hours_watched_per_week")

for random_state in range(5):

    # Take a random 80% sample from the training data.
    X_sample = X_train.sample(frac=0.8, random_state=random_state)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_sample_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_sample_pipeline.fit(X_sample, y_sample)

    linear_coefficient = (
        linear_sample_pipeline.named_steps["model"].coef_[hours_index]
    )

    linear_hours_coefficients.append(linear_coefficient)

    # Ridge with alpha=30
    ridge_sample_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_sample_pipeline.fit(X_sample, y_sample)

    ridge_coefficient = (
        ridge_sample_pipeline.named_steps["model"].coef_[hours_index]
    )

    ridge_hours_coefficients.append(ridge_coefficient)


print("Linear Regression coefficients:", linear_hours_coefficients)
print("Ridge coefficients:", ridge_hours_coefficients)

linear_std = np.std(linear_hours_coefficients, ddof=0)
ridge_std = np.std(ridge_hours_coefficients, ddof=0)

print(f"\nLinear Regression population std: {linear_std:.4f}")
print(f"Ridge population std: {ridge_std:.4f}")

# ============================================================
# STAGE 4: REVENUE AT RISK
# ============================================================

print("\n========== REVENUE AT RISK ==========")

# Load Part B test-set predictions.
test_scores = pd.read_csv(OUTPUTS / "test_scores.csv")

# Get the actual churn outcome and spend-model features
# from the clean subscriber data.
actual_subscribers = subscribers[
    ["subscriber_id", "churned"] + SPEND_FEATURES
].copy()

# Remove the predicted class from test_scores, if present.
# We need the actual churn outcome for evaluation.
if "churned" in test_scores.columns:
    test_scores = test_scores.drop(columns=["churned"])

# Join Part B probabilities with actual subscriber data.
priority_data = test_scores.merge(
    actual_subscribers,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Predict next-cycle recharge for all test subscribers,
# including subscribers who actually churned.
if priority_data[SPEND_FEATURES].isna().any().any():
    raise ValueError("Missing spend-model features in test subscribers.")

priority_data["predicted_next_recharge_inr"] = (
    best_ridge_pipeline.predict(priority_data[SPEND_FEATURES])
)

# Calculate expected revenue at risk.
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# Add segment names.
segment_lookup = pd.read_csv(OUTPUTS / "segments.csv")[
    ["subscriber_id", "segment_name"]
]

priority_data = priority_data.merge(
    segment_lookup,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Select the top 15 subscribers by revenue at risk.
retention_priority = (
    priority_data
    .sort_values("revenue_at_risk_inr", ascending=False)
    .head(15)
    [
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned"
        ]
    ]
    .copy()
)

# Save the final priority list.
priority_path = OUTPUTS / "retention_priority.csv"
retention_priority.to_csv(priority_path, index=False)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(retention_priority.to_string(index=False))

total_risk = retention_priority["revenue_at_risk_inr"].sum()
actual_churners = int(retention_priority["churned"].sum())

print(f"\nTotal revenue at risk in top 15: Rs. {total_risk:,.2f}")
print(f"Actually churned among top 15: {actual_churners}/15")

print(f"\nSaved to: {priority_path}")
print("Number of rows:", len(retention_priority))
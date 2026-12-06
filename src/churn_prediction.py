
from pathlib import Path
from scipy import sparse
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from features import (
    build_model_data,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "clean"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

SUBSCRIBERS_FILE = DATA / "subscribers.csv"
RECHARGES_FILE = DATA / "recharges.csv"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")

TARGET = "churned"


# --------------------------------------------------
# 2. LOAD DATA AND BUILD MODELLING TABLE
# --------------------------------------------------

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
recharges = pd.read_csv(RECHARGES_FILE)

model_data = build_model_data(subscribers, recharges)

# Convert target to numeric
model_data[TARGET] = pd.to_numeric(
    model_data[TARGET],
    errors="raise"
).astype(int)


# --------------------------------------------------
# 3. DEFINE FEATURES
# --------------------------------------------------

numeric_features = NUMERIC_FEATURES
categorical_features = CATEGORICAL_FEATURES

# Leakage columns remain excluded from normal features
leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

print("\n========== MODELLING TABLE ==========")
print("Rows:", len(model_data))
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print(
    "Missing recency_days:",
    model_data["recency_days"].isna().sum()
)

print("\n========== CLASS BALANCE ==========")
print(model_data[TARGET].value_counts().sort_index())
print(
    "Churn percentage:",
    round(model_data[TARGET].mean() * 100, 2),
    "%"
)

model_data.to_csv(
    OUTPUTS / "modelling_table.csv",
    index=False
)


# --------------------------------------------------
# 6. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

# First, reserve 20% for the test set
train_validation, test = train_test_split(
    model_data,
    test_size=0.2,
    stratify=model_data[TARGET],
    random_state=42
)

# Split the remaining 80% into train and validation
# 25% of 80% = 20% of the complete dataset
train, validation = train_test_split(
    train_validation,
    test_size=0.25,
    stratify=train_validation[TARGET],
    random_state=42
)

print("\n========== DATA SPLIT ==========")

for name, dataset in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(
        f"{name}: rows={len(dataset)}, "
        f"churners={dataset[TARGET].sum()}"
    )


# --------------------------------------------------
# 7. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    return preprocessor


# --------------------------------------------------
# 8. LEAKAGE EXPERIMENT
# --------------------------------------------------

X_train = train[
    numeric_features + categorical_features
]

y_train = train[TARGET]

x_validation = validation[
    numeric_features + categorical_features
]

y_validation = validation[TARGET]


def run_random_forest(
    numeric_cols,
    categorical_cols,
    include_leakage
):

    if include_leakage:
        numeric_cols = numeric_cols + leakage_numeric
        categorical_cols = (
            categorical_cols + leakage_categorical
        )

    all_features = numeric_cols + categorical_cols

    X_train_model = train[all_features]
    x_validation_model = validation[all_features]

    preprocessor = create_preprocessor(
        numeric_cols,
        categorical_cols
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        )
    ])

    model.fit(X_train_model, y_train)

    predictions = model.predict(x_validation_model)

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    churn_f1 = f1_score(
        y_validation,
        predictions,
        pos_label=1
    )

    return accuracy, churn_f1


# With leakage columns
leaky_accuracy, leaky_f1 = run_random_forest(
    numeric_features,
    categorical_features,
    include_leakage=True
)

# Without leakage columns
clean_accuracy, clean_f1 = run_random_forest(
    numeric_features,
    categorical_features,
    include_leakage=False
)


# --------------------------------------------------
# 9. DISPLAY LEAKAGE RESULTS
# --------------------------------------------------

print("\n========== LEAKAGE EXPERIMENT ==========")

print(
    "WITH leakage columns:",
    f"Accuracy={leaky_accuracy:.3f},",
    f"Churn F1={leaky_f1:.3f}"
)

print(
    "WITHOUT leakage columns:",
    f"Accuracy={clean_accuracy:.3f},",
    f"Churn F1={clean_f1:.3f}"
)

print("\nLeakage columns:")
print(leakage_numeric + leakage_categorical)


# --------------------------------------------------
# 10. PREPROCESSING WITHOUT LEAKAGE
# --------------------------------------------------

print("\n========== PREPROCESSING ==========")

# Use only the training rows to fit preprocessing
preprocessor = create_preprocessor(
    numeric_features,
    categorical_features
)

X_train_raw = train[
    numeric_features + categorical_features
]

x_validation_raw = validation[
    numeric_features + categorical_features
]

# Fit on training data and transform training data
X_train_transformed = preprocessor.fit_transform(
    X_train_raw
)

# Transform validation data using the already-fitted preprocessor
x_validation_transformed = preprocessor.transform(
    x_validation_raw
)

# Number of output columns
feature_names = preprocessor.get_feature_names_out()

print("Number of output columns:", len(feature_names))
print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", x_validation_transformed.shape)

# Get learned numeric imputer statistics
numeric_transformer = preprocessor.named_transformers_["numeric"]

imputer = numeric_transformer.named_steps["imputer"]
scaler = numeric_transformer.named_steps["scaler"]

# Age is the second numeric feature
age_index = numeric_features.index("age")
median_age = imputer.statistics_[age_index]

print("Learned median age:", median_age)

# Tenure is the first numeric feature
tenure_index = numeric_features.index("tenure_months")

scaler_tenure_mean = scaler.mean_[tenure_index]

# Calculate the mean using the complete modelling dataset
full_data_tenure_mean = model_data["tenure_months"].mean()

print("Scaler learned tenure mean:", round(scaler_tenure_mean, 2))
print("Full-data tenure mean:", round(full_data_tenure_mean, 2))

# Verify that transformed training data has no missing values
if sparse.issparse(X_train_transformed):
    has_missing = pd.isna(X_train_transformed.data).any()
else:
    has_missing = pd.isna(X_train_transformed).any()

print("Missing values after transformation:", has_missing)

assert has_missing == False, "Missing values remain after transformation!"

# Also verify the expected output column count
assert len(feature_names) == 31, "Unexpected number of output columns!"

print("\nPreprocessing verification passed.")


# --------------------------------------------------
# 11. BASELINE AND SIMPLE MODELS
# --------------------------------------------------

print("\n========== MAJORITY CLASS BASELINE ==========")

# Always predict that the subscriber stays (class 0)
baseline_predictions = [0] * len(validation)

baseline_accuracy = accuracy_score(
    y_validation,
    baseline_predictions
)

baseline_f1 = f1_score(
    y_validation,
    baseline_predictions,
    pos_label=1,
    zero_division=0
)

print("Accuracy:", round(baseline_accuracy, 3))
print("Churn F1:", round(baseline_f1, 3))


# --------------------------------------------------
# 12. LOGISTIC REGRESSION
# --------------------------------------------------

print("\n========== LOGISTIC REGRESSION ==========")

logistic_model = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_train_predictions = logistic_model.predict(X_train)
logistic_validation_predictions = logistic_model.predict(x_validation)

print(
    "Training accuracy:",
    round(
        accuracy_score(y_train, logistic_train_predictions),
        3
    )
)

print(
    "Validation accuracy:",
    round(
        accuracy_score(y_validation, logistic_validation_predictions),
        3
    )
)

print(
    "Validation precision:",
    round(
        precision_score(
            y_validation,
            logistic_validation_predictions,
            pos_label=1
        ),
        3
    )
)

print(
    "Validation recall:",
    round(
        recall_score(
            y_validation,
            logistic_validation_predictions,
            pos_label=1
        ),
        3
    )
)

print(
    "Validation F1:",
    round(
        f1_score(
            y_validation,
            logistic_validation_predictions,
            pos_label=1
        ),
        3
    )
)


# --------------------------------------------------
# 13. UNRESTRICTED DECISION TREE
# --------------------------------------------------

print("\n========== UNRESTRICTED DECISION TREE ==========")

tree_model = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    (
        "classifier",
        DecisionTreeClassifier(random_state=42)
    )
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_validation_predictions = tree_model.predict(x_validation)

print(
    "Training accuracy:",
    round(
        accuracy_score(y_train, tree_train_predictions),
        3
    )
)

print(
    "Validation churn F1:",
    round(
        f1_score(
            y_validation,
            tree_validation_predictions,
            pos_label=1
        ),
        3
    )
)


# --------------------------------------------------
# 14. DEFAULT RANDOM FOREST
# --------------------------------------------------

print("\n========== DEFAULT RANDOM FOREST ==========")

rf_model = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
])

rf_model.fit(X_train, y_train)

rf_train_predictions = rf_model.predict(X_train)
rf_validation_predictions = rf_model.predict(x_validation)

print(
    "Training accuracy:",
    round(
        accuracy_score(y_train, rf_train_predictions),
        3
    )
)

print(
    "Validation churn F1:",
    round(
        f1_score(
            y_validation,
            rf_validation_predictions,
            pos_label=1
        ),
        3
    )
)


# --------------------------------------------------
# 15. DECISION TREE MAX_DEPTH EXPERIMENT
# --------------------------------------------------

print("\n========== DECISION TREE DEPTH EXPERIMENT ==========")

depth_results = []

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", create_preprocessor(
            numeric_features,
            categorical_features
        )),
        (
            "classifier",
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=42
            )
        )
    ])

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    validation_predictions = depth_model.predict(x_validation)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    validation_f1 = f1_score(
        y_validation,
        validation_predictions,
        pos_label=1
    )

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": round(train_accuracy, 3),
        "validation_f1": round(validation_f1, 3)
    })

depth_table = pd.DataFrame(depth_results)

print(depth_table.to_string(index=False))

best_depth_row = depth_table.loc[
    depth_table["validation_f1"].idxmax()
]

print(
    "\nBest max_depth:",
    best_depth_row["max_depth"]
)

print(
    "Best validation F1:",
    best_depth_row["validation_f1"]
)


# ============================================================
# STAGE 5: HYPERPARAMETER TUNING
# ============================================================

print("\n========== HYPERPARAMETER TUNING ==========")

# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ---------------- LOGISTIC REGRESSION ----------------

lr_pipeline = Pipeline(steps=[
    ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
    ("model", LogisticRegression(max_iter=1000))
])

lr_params = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION")
print("Best parameters:", lr_grid.best_params_)
print("Best mean CV F1:", round(lr_grid.best_score_, 3))
print("CV F1 standard deviation:",
      round(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_], 3))


# ---------------- RANDOM FOREST ----------------

rf_pipeline = Pipeline(steps=[
    ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
    ("model", RandomForestClassifier(random_state=42))
])

rf_params = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\nRANDOM FOREST")
print("Best parameters:", rf_grid.best_params_)
print("Best mean CV F1:", round(rf_grid.best_score_, 3))
print("CV F1 standard deviation:",
      round(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_], 3))


# Keep the best tuned models for the next stage
best_lr_model = lr_grid.best_estimator_
best_rf_model = rf_grid.best_estimator_


# ============================================================
# STAGE 6: THRESHOLD SELECTION
# ============================================================

print("\n========== THRESHOLD SELECTION ==========")

THRESHOLDS = [round(x, 2) for x in
              [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
               0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
               0.80, 0.85, 0.90]]

FN_COST = 1200
FP_COST = 300


def evaluate_threshold(model, X, y, threshold):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn = ((y == 0) & (predictions == 0)).sum()
    fp = ((y == 0) & (predictions == 1)).sum()
    fn = ((y == 1) & (predictions == 0)).sum()
    tp = ((y == 1) & (predictions == 1)).sum()

    cost = FN_COST * fn + FP_COST * fp

    return {
        "threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "cost": cost
    }


# Evaluate thresholds on validation data only
lr_threshold_results = [
    evaluate_threshold(best_lr_model, x_validation, y_validation, t)
    for t in THRESHOLDS
]

rf_threshold_results = [
    evaluate_threshold(best_rf_model, x_validation, y_validation, t)
    for t in THRESHOLDS
]

lr_threshold_df = pd.DataFrame(lr_threshold_results)
rf_threshold_df = pd.DataFrame(rf_threshold_results)

print("\nLOGISTIC REGRESSION VALIDATION RESULTS")
print(lr_threshold_df.round(3).to_string(index=False))

print("\nRANDOM FOREST VALIDATION RESULTS")
print(rf_threshold_df.round(3).to_string(index=False))


# Select threshold with minimum validation cost
best_lr_row = lr_threshold_df.loc[lr_threshold_df["cost"].idxmin()]
best_rf_row = rf_threshold_df.loc[rf_threshold_df["cost"].idxmin()]

best_lr_threshold = float(best_lr_row["threshold"])
best_rf_threshold = float(best_rf_row["threshold"])

print("\nSELECTED THRESHOLDS")
print("Logistic Regression:", best_lr_threshold)
print("Random Forest:", best_rf_threshold)

print("\nMINIMUM VALIDATION COST")
print("Logistic Regression: ₹", int(best_lr_row["cost"]))
print("Random Forest: ₹", int(best_rf_row["cost"]))

# Separate test features and target
x_test = test[numeric_features + categorical_features]
y_test = test[TARGET]
# ============================================================
# STAGE 7: FINAL TEST EVALUATION
# ============================================================

print("\n========== FINAL TEST EVALUATION ==========")

# Evaluate using thresholds selected on validation data
lr_test_result = evaluate_threshold(
    best_lr_model,
    x_test,
    y_test,
    best_lr_threshold
)

rf_test_result = evaluate_threshold(
    best_rf_model,
    x_test,
    y_test,
    best_rf_threshold
)

test_results = pd.DataFrame([
    {"model": "Logistic Regression", **lr_test_result},
    {"model": "Random Forest", **rf_test_result}
])

print(test_results.round(3).to_string(index=False))


# ---------------- COST BASELINES ----------------

# Baseline 1: Take no action
# All actual churners are missed (false negatives).
no_action_cost = FN_COST * int(y_test.sum())

# Baseline 2: Offer retention action to everyone
# All actual non-churners become false positives.
offer_everyone_cost = FP_COST * int((y_test == 0).sum())

print("\n========== TEST COST BASELINES ==========")
print("No action cost: ₹", no_action_cost)
print("Offer everyone cost: ₹", offer_everyone_cost)


# ---------------- ASSIGNMENT ACCEPTANCE CHECKS ----------------

print("\n========== ASSIGNMENT ACCEPTANCE CHECKS ==========")

for _, result in test_results.iterrows():
    print("\nModel:", result["model"])
    print("Cost <= ₹74,160:", result["cost"] <= 74160)
    print("Recall >= 0.55:", result["recall"] >= 0.55)
    print("F1 >= 0.50:", result["f1"] >= 0.50)


# ============================================================
# STAGE 8: FEATURE IMPORTANCE, SAVE MODEL AND TEST SCORES
# ============================================================

print("\n========== STAGE 8: MODEL INTERPRETATION ==========")

# ---------------- RANDOM FOREST FEATURE IMPORTANCE ----------------

rf_preprocessor = best_rf_model.named_steps["preprocessor"]
rf_classifier = best_rf_model.named_steps["model"]

feature_names = rf_preprocessor.get_feature_names_out()
importances = rf_classifier.feature_importances_

rf_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(rf_importance.head(5).to_string(index=False))


# ---------------- LOGISTIC REGRESSION COEFFICIENTS ----------------

lr_preprocessor = best_lr_model.named_steps["preprocessor"]
lr_classifier = best_lr_model.named_steps["model"]

lr_feature_names = lr_preprocessor.get_feature_names_out()
lr_coefficients = lr_classifier.coef_[0]

lr_coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

lr_coefficient_df["absolute_coefficient"] = (
    lr_coefficient_df["coefficient"].abs()
)

lr_coefficient_df = lr_coefficient_df.sort_values(
    "absolute_coefficient",
    ascending=False
)

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(lr_coefficient_df.head(10).to_string(index=False))


# ---------------- SAVE SELECTED MODEL ----------------

selected_model = best_lr_model
selected_threshold = best_lr_threshold

model_path = OUTPUTS / "churn_model.joblib"

joblib.dump(selected_model, model_path)

print("\nSelected model:", "Logistic Regression")
print("Selected threshold:", selected_threshold)
print("Model saved to:", model_path)


# ---------------- RELOAD AND VERIFY MODEL ----------------

loaded_model = joblib.load(model_path)

original_probabilities = selected_model.predict_proba(x_test)[:, 1]
loaded_probabilities = loaded_model.predict_proba(x_test)[:, 1]

original_predictions = (
    original_probabilities >= selected_threshold
).astype(int)

loaded_predictions = (
    loaded_probabilities >= selected_threshold
).astype(int)

assert (original_probabilities == loaded_probabilities).all()
assert (original_predictions == loaded_predictions).all()

print("\nModel reload verification passed.")
print("Predictions are identical after reloading.")


# ---------------- GENERATE TEST SCORES ----------------

test_scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"].values,
    "churn_probability": loaded_probabilities,
    "churned": loaded_predictions
})

scores_path = OUTPUTS / "test_scores.csv"
test_scores.to_csv(scores_path, index=False)

print("\n========== TEST SCORES ==========")
print("Rows:", len(test_scores))
print("Columns:", test_scores.columns.tolist())
print("Predicted churners:", int(test_scores["churned"].sum()))
print("Saved to:", scores_path)

assert len(test_scores) == 480
assert test_scores["subscriber_id"].is_unique
assert not test_scores.isnull().any().any()

print("\nStage 8 completed successfully.")

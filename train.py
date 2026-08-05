"""
train.py
Reproduces the data-cleaning + preprocessing + XGBoost pipeline from the
notebook and saves everything needed to serve predictions:
  - model.joblib          (tuned XGBoost classifier)
  - encoder.joblib         (fitted OneHotEncoder for categorical columns)
  - scaler.joblib          (fitted StandardScaler for numeric columns)
  - label_encoder.joblib   (target encoder: Alive=0, Dead=1)
  - feature_columns.joblib (exact column order the model expects)
  - metadata.joblib        (cat_cols, num_cols, and category options for the UI)

Run once locally:  python train.py
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

RANDOM_STATE = 42

print("Loading data...")
df = pd.read_csv("Breast_Cancer.csv")
df = df.drop_duplicates()
assert df.isnull().sum().sum() == 0, "Unexpected missing values detected."

X = df.drop(columns=["Status"])
y = df["Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

cat_cols = X_train.select_dtypes(include="object").columns.tolist()
num_cols = X_train.select_dtypes(exclude="object").columns.tolist()

print("Encoding categorical features...")
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoder.fit(X_train[cat_cols])

X_train_cat = pd.DataFrame(
    encoder.transform(X_train[cat_cols]),
    columns=encoder.get_feature_names_out(cat_cols),
    index=X_train.index,
)
X_test_cat = pd.DataFrame(
    encoder.transform(X_test[cat_cols]),
    columns=encoder.get_feature_names_out(cat_cols),
    index=X_test.index,
)

X_train_encoded = pd.concat([X_train[num_cols], X_train_cat], axis=1)
X_test_encoded = pd.concat([X_test[num_cols], X_test_cat], axis=1)

le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)   # Alive -> 0, Dead -> 1
y_test_encoded = le.transform(y_test)

print("Scaling numeric features...")
scaler = StandardScaler()
X_train_encoded[num_cols] = scaler.fit_transform(X_train_encoded[num_cols])
X_test_encoded[num_cols] = scaler.transform(X_test_encoded[num_cols])

print("Balancing classes with SMOTE (train set only)...")
smote = SMOTE(random_state=RANDOM_STATE)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_encoded, y_train_encoded)

print("Training XGBoost with grid search (this can take a minute)...")
param_grid = {"n_estimators": [100, 200], "max_depth": [3, 6], "learning_rate": [0.01, 0.1]}
grid_xgb = GridSearchCV(
    XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
    param_grid, cv=3, scoring="f1", n_jobs=-1
)
grid_xgb.fit(X_train_resampled, y_train_resampled)
xgb_best = grid_xgb.best_estimator_
print("Best params:", grid_xgb.best_params_)

# Quick sanity check on held-out test set
from sklearn.metrics import accuracy_score, roc_auc_score
y_pred = xgb_best.predict(X_test_encoded)
y_proba = xgb_best.predict_proba(X_test_encoded)[:, 1]
print(f"Test accuracy: {accuracy_score(y_test_encoded, y_pred):.3f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test_encoded, y_proba):.3f}")

print("Saving artifacts...")
joblib.dump(xgb_best, "model.joblib")
joblib.dump(encoder, "encoder.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(le, "label_encoder.joblib")
joblib.dump(X_train_encoded.columns.tolist(), "feature_columns.joblib")

metadata = {
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "category_options": {c: sorted(df[c].dropna().unique().tolist()) for c in cat_cols},
    "numeric_ranges": {c: (float(df[c].min()), float(df[c].max())) for c in num_cols},
}
joblib.dump(metadata, "metadata.joblib")

print("Done. Artifacts saved in the current folder.")

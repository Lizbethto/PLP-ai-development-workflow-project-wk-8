"""
AI READMISSION RISK PREDICTION SYSTEM
-------------------------------------
This script implements the full workflow for predicting
patient readmission within 30 days using machine learning.

Includes:
- Data loading
- Preprocessing
- Feature Engineering
- Train/Validation/Test Split
- Model Development
- Hyperparameter Tuning
- Evaluation (Precision, Recall, Confusion Matrix)
- Deployment Simulation (API-style prediction + concept drift check)
"""

# =========================================================
# 1. IMPORT LIBRARIES
# =========================================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# =========================================================
# 2. LOAD DATA (SIMULATED)
# In real deployment, data comes from hospital EHR systems.
# =========================================================
data = pd.DataFrame({
    "age": np.random.randint(20, 90, 500),
    "previous_admissions": np.random.randint(0, 5, 500),
    "length_of_stay": np.random.randint(1, 20, 500),
    "has_chronic_disease": np.random.randint(0, 2, 500),
    "medication_non_adherence": np.random.randint(0, 2, 500),
    "readmitted_30_days": np.random.randint(0, 2, 500)
})

# Target variable
y = data["readmitted_30_days"]
X = data.drop("readmitted_30_days", axis=1)

# =========================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# =========================================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

# =========================================================
# 4. PREPROCESSING PIPELINE
# StandardScaler normalizes numeric values
# =========================================================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42))
])

# =========================================================
# 5. HYPERPARAMETER TUNING
# GridSearchCV finds best-performing model parameters.
# =========================================================
params = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 5, 10]
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=params,
    scoring="precision",
    cv=3,
    verbose=1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# =========================================================
# 6. EVALUATION ON TEST SET
# =========================================================
y_pred = best_model.predict(X_test)

conf_mat = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("CONFUSION MATRIX:\n", conf_mat)
print("\nPRECISION:", precision)
print("RECALL:", recall)

# =========================================================
# 7. SIMPLE DEPLOYMENT API SIMULATION
# This function mimics how the model would be used in the hospital system.
# =========================================================
def predict_readmission(patient_data: dict):
    """
    Accepts: patient_data in dictionary form
    Returns: probability of readmission within 30 days
    """
    df = pd.DataFrame([patient_data])
    prob = best_model.predict_proba(df)[0][1]
    return round(prob, 3)

# Example API test
sample_patient = {
    "age": 55,
    "previous_admissions": 2,
    "length_of_stay": 5,
    "has_chronic_disease": 1,
    "medication_non_adherence": 0
}
print("\nSample Prediction:", predict_readmission(sample_patient))

# =========================================================
# 8. CONCEPT DRIFT MONITORING
# Concept drift = changes in data patterns over time.
# =========================================================
def detect_concept_drift(new_data: pd.DataFrame):
    """
    Compares new incoming patient data distribution
    to historical training data distribution.
    """
    drift_report = {}
    for col in X.columns:
        old_mean = X[col].mean()
        new_mean = new_data[col].mean()

        # If mean shifts more than 20%, raise a drift alert
        if abs(new_mean - old_mean) / old_mean > 0.20:
            drift_report[col] = "POSSIBLE DRIFT"
        else:
            drift_report[col] = "Stable"
    return drift_report

# Example drift test with new data batch
new_batch = data.sample(50)
print("\nCONCEPT DRIFT CHECK:")
print(detect_concept_drift(new_batch))

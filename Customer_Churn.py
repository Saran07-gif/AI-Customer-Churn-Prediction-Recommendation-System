# ==========================================
# 🔥 FULL AI CUSTOMER CHURN SYSTEM (20 FEATURES)
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.utils import class_weight

from imblearn.over_sampling import SMOTE

import joblib

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("Telco-Customer-Churn.csv")
print("Dataset Shape:", df.shape)

# ==========================================
# 2. CLEANING + FEATURE ENGINEERING
# ==========================================

df = df.drop("customerID", axis=1)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

# Feature Engineering
df["AvgMonthlyCharge"] = df["TotalCharges"] / (df["tenure"] + 1)

# ==========================================
# 3. ENCODING
# ==========================================

cat_cols = df.select_dtypes(include="object").columns
le = LabelEncoder()

for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# ==========================================
# 4. SPLIT DATA
# ==========================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# 5. HANDLE IMBALANCE (SMOTE)
# ==========================================

sm = SMOTE(random_state=42)
X_train, y_train = sm.fit_resample(X_train, y_train)

# ==========================================
# 6. SCALING
# ==========================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# 7. MODEL 1 - RANDOM FOREST + HYPERPARAM TUNING
# ==========================================

rf_params = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params,
    cv=3,
    scoring="accuracy"
)

rf_grid.fit(X_train, y_train)
rf_model = rf_grid.best_estimator_

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

print("\n===== RANDOM FOREST =====")
print("Best Params:", rf_grid.best_params_)
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("ROC-AUC:", roc_auc_score(y_test, rf_prob))

# ==========================================
# 8. MODEL 2 - LOGISTIC REGRESSION
# ==========================================

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

print("\n===== LOGISTIC REGRESSION =====")
print("Accuracy:", accuracy_score(y_test, lr_pred))

# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

importances = rf_model.feature_importances_
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop Features Influencing Churn:")
print(feat_imp.head(10))

# ==========================================
# 10. CUSTOMER SEGMENTATION (KMEANS)
# ==========================================

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

df["Cluster"] = clusters

print("\nCustomer Segments Created:", df["Cluster"].value_counts())

# ==========================================
# 11. SIMPLE CLV MODEL
# ==========================================

df["CLV"] = df["MonthlyCharges"] * df["tenure"]

print("\nSample CLV values:")
print(df["CLV"].head())

# ==========================================
# 12. RECOMMENDATION SYSTEM
# ==========================================

def recommend(prob):
    if prob > 0.7:
        return "🔥 High Risk → Offer discount + premium support"
    elif prob > 0.4:
        return "⚠️ Medium Risk → Offer cashback"
    else:
        return "✅ Low Risk → No action needed"

# ==========================================
# 13. PREDICTION FUNCTION
# ==========================================

def predict_customer(sample):
    sample = np.array(sample).reshape(1, -1)
    sample = scaler.transform(sample)

    prob = rf_model.predict_proba(sample)[0][1]

    print("\n====================")
    print("Churn Probability:", round(prob, 3))
    print(recommend(prob))
    print("====================")

    return prob

# ==========================================
# 14. SAVE MODEL
# ==========================================

joblib.dump(rf_model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully!")

# ==========================================
# 15. TEST PREDICTION
# ==========================================

sample = X.iloc[0].values
predict_customer(sample)

# ==========================================
# 16. CHURN DISTRIBUTION (ANALYTICS)
# ==========================================

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# ==========================================
# END OF FULL SYSTEM
# ==========================================
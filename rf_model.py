"""
Random Forest Classifier - Fraud Detection
DataCo Supply Chain Dataset
Part B: Group Practical Assessment - APP4080 Collaborative Software Development

Run this after placing DataCoSupplyChainDataset.csv in the same folder.
Install requirements first if needed: pip install pandas scikit-learn
"""

import time
import warnings
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# 1. Load dataset
df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin-1")
print("Dataset loaded:", df.shape)

# 2. Create fraud label
df["Fraud"] = (df["Order Status"] == "SUSPECTED_FRAUD").astype(int)
print("Fraud rate: {:.2%}".format(df["Fraud"].mean()))

# 3. Feature selection (same as SVM model for fair comparison)
features = [
    "Order Item Quantity",
    "Order Item Discount",
    "Order Item Product Price",
    "Order Profit Per Order",
    "Sales",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
]

le = LabelEncoder()
df["Shipping Mode Enc"] = le.fit_transform(df["Shipping Mode"].astype(str))
features.append("Shipping Mode Enc")

df = df[features + ["Fraud"]].dropna()
print("Usable rows:", len(df))

# 4. Train/test split (same random_state as SVM for consistency)
X = df[features]
y = df["Fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Train:", len(X_train), "| Test:", len(X_test))

# 5. Train Random Forest
start = time.time()

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)
model.fit(X_train, y_train)

train_time = time.time() - start
print("Training time: {:.2f}s".format(train_time))

# 6. Evaluate
y_pred = model.predict(X_test)

print("Accuracy  :", round(accuracy_score(y_test, y_pred), 4))
print("Precision :", round(precision_score(y_test, y_pred), 4))
print("Recall    :", round(recall_score(y_test, y_pred), 4))
print("F1-Score  :", round(f1_score(y_test, y_pred), 4))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print("  TN={}  FP={}".format(cm[0, 0], cm[0, 1]))
print("  FN={}  TP={}".format(cm[1, 0], cm[1, 1]))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Fraud", "Fraud"]))

# 7. Feature importance
print("\nFeature Importance:")
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
for feat, imp in importances.items():
    print("{:<40} {:.4f}".format(feat, imp))

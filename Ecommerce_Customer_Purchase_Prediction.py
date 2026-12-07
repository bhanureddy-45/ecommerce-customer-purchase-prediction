# E-Commerce Customer Purchase Prediction Using Logistic Regression
# Install if needed: pip install pandas numpy scikit-learn matplotlib

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

DATA_PATH = "Ecommerce_Purchase_Prediction_DataSet.csv"
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Purchase", "Customer_ID"])
y = df["Purchase"]
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        a = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(a, 25, axis=0), np.nanpercentile(a, 75, axis=0)
        iqr = q3 - q1
        self.low_, self.high_ = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

numeric_pipe = Pipeline([
    ("outlier_handling", IQRClipper()),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("categorical", categorical_pipe, cat_cols)
])
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print("Dataset shape:", df.shape)
print("Missing values by column:\n", df.isnull().sum())
print("\nEvaluation:")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Precision:", round(precision_score(y_test, pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, pred, zero_division=0), 4))
print("F1-score:", round(f1_score(y_test, pred, zero_division=0), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, prob), 4))
print("\nConfusion matrix:\n", confusion_matrix(y_test, pred))
print("\nClassification report:\n", classification_report(y_test, pred, target_names=["No Purchase", "Purchase"]))

# Example prediction for one test customer
sample = X_test.iloc[[0]]
label = model.predict(sample)[0]
score = model.predict_proba(sample)[0, 1]
print("\nSample prediction:", "Purchase" if label == 1 else "No Purchase")
print("Purchase probability:", f"{score:.2%}")


import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
df = pd.read_csv("data/cleaned_churn.csv")

# Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Identify Column Types
categorical = X.select_dtypes(include=["object", "str"]).columns
numerical = X.select_dtypes(
    include=["int64", "float64"]
).columns

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Improved Logistic Regression
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", model)
])

# Train Model
pipeline.fit(X_train, y_train)

# Predictions
predictions = pipeline.predict(X_test)

# Evaluation
print("\nImproved Logistic Regression")
print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

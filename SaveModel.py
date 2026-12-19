
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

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

# Improved Model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

# Create Pipeline
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", model)
])

# Train Model
pipeline.fit(X_train, y_train)

# Save Model
joblib.dump(pipeline, "churn_model.pkl")

print("Model Saved Successfully ^o^ ")

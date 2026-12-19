
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

df = pd.read_csv("data/cleaned_churn.csv")

X = df.drop("Churn", axis=1)
y = df["Churn"]

categorical = X.select_dtypes(include="object").columns
numerical = X.select_dtypes(
    include=["int64", "float64"]
).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     categorical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    print("\n❁", name, "❁")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1 Score:", f1_score(y_test, predictions))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))


    # Graph
    import matplotlib.pyplot as plt
import numpy as np

# Model Performance Data
models = ['Logistic Regression', 'Decision Tree', 'Random Forest']

metrics = {
    'Accuracy': [80.55, 72.89, 77.79],
    'Precision': [65.72, 48.96, 60.34],
    'Recall': [55.88, 50.53, 47.59],
    'F1 Score': [60.40, 49.74, 53.21],
    'ROC-AUC': [84.19, 65.73, 81.64]
}

# Graph Settings
x = np.arange(len(models))
width = 0.15

plt.figure(figsize=(13, 7))

colors = ["#64E1F7", "#FF76B4", "#F0E04C",
          "#AA47EC", "#67F58A"]

# Create Bars
for i, (metric, values) in enumerate(metrics.items()):
    bars = plt.bar(
        x + (i - 2) * width,
        values,
        width,
        label=metric,
        color=colors[i]
    )

    # Display values on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f'{height:.1f}',
            ha='center',
            fontsize=8
        )

# Customize Graph
plt.title('Customer Churn - Model Performance Comparison',
          fontsize=16, fontweight='bold', pad=20)

plt.xlabel('Machine Learning Models', fontsize=12)
plt.ylabel('Performance (%)', fontsize=12)

plt.xticks(x, models, fontsize=10)
plt.ylim(0, 100)

plt.legend(title='Evaluation Metrics', loc='upper right')
plt.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('Model_Comparison.png', dpi=300)
plt.show()

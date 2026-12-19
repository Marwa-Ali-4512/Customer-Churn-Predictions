import pandas as pd

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Remove duplicate rows
df = df.drop_duplicates()

# Remove unnecessary column
df = df.drop("customerID", axis=1)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Convert target column into numbers
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Save cleaned dataset
df.to_csv("data/cleaned_churn.csv", index=False)

print("Data Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nCleaned Data Saved Successfully!")
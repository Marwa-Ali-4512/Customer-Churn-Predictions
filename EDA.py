# Exploratory Data Analysis
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/cleaned_churn.csv")

# Dataset Overview
print("Dataset Shape:", df.shape)
print("\nStatistical Summary:")
print(df.describe())

# Churn Distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Churn Count
df["Churn"].value_counts().plot(
    kind="bar", title="Customer Churn Distribution"
)
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()

# Monthly Charges Distribution
plt.hist(df["MonthlyCharges"], bins=20)
plt.title("Monthly Charges Distribution")
plt.xlabel("Monthly Charges")
plt.ylabel("Frequency")
plt.show()

# Tenure Distribution
plt.hist(df["tenure"], bins=20)
plt.title("Customer Tenure Distribution")
plt.xlabel("Tenure (Months)")
plt.ylabel("Frequency")
plt.show()

# Contract vs Churn
pd.crosstab(
    df["Contract"], df["Churn"]
).plot(kind="bar")

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()


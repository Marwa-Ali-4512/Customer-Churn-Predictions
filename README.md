# Customer Churn Prediction

## Overview
A Machine Learning classification project that predicts whether a customer is likely to leave a telecommunications company.

The project explores customer data, trains multiple classification models, evaluates their performance, and makes predictions on new customer data.

## Dataset
IBM Telco Customer Churn Dataset.

- Total Customers: 7,043
- Features: 19
- Target Variable: Churn

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Models
- Logistic Regression
- Decision Tree
- Random Forest

## Project Workflow
1. Data Cleaning
2. Exploratory Data Analysis (EDA)
3. Feature Selection
4. Data Preprocessing and Encoding
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Model Comparison
9. Model Improvement
10. Model Saving
11. Prediction on New Customer Data

## Model Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

## Model Comparison Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 80.55% |
| Decision Tree | 72.89% |
| Random Forest | 77.79% |

## Model Improvement
Logistic Regression was improved using `class_weight="balanced"`.

Improved Model Results:
- Accuracy: 73.81%
- Precision: 50%
- Recall: 78%
- F1-Score: 61%

The improved model achieved higher recall, helping identify more customers likely to churn.

## Saved Model
The trained Logistic Regression pipeline is saved as `churn_model.pkl` using Joblib.

## Prediction
The project includes a prediction script that uses the saved model to predict whether a new customer is likely to churn or stay.

## Objective
To understand customer churn patterns and apply Machine Learning classification techniques to predict customers who may leave a telecommunications company.

## Learning Outcomes
- Data cleaning and preprocessing
- Exploratory data analysis and visualization
- Classification algorithms
- Model evaluation and comparison
- Handling imbalanced datasets
- Saving and loading trained Machine Learning models

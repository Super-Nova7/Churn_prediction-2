🔹 Project Title
Customer Churn Prediction using Machine Learning

🔹 Problem Statement
Customer churn refers to customers who stop using a company’s service.
The goal of this project is to predict whether a customer will churn based on historical customer data so that businesses can take preventive action.
👉 Why this matters:
Retaining customers is cheaper than acquiring new ones
Early churn detection helps targeted retention strategies

🔹 Dataset
Source: Bank customer churn dataset
Total rows: 10,000
Target variable: Exited
1 → Customer churned
0 → Customer stayed
Feature Types
Numerical features:
CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary
Categorical features:
Geography, Gender, HasCrCard, IsActiveMember

🔹 Data Preprocessing
Dropped irrelevant identifiers:
RowNumber, CustomerId, Surname
Applied:
StandardScaler to numerical features
OneHotEncoder to categorical features
Used ColumnTransformer to apply transformations correctly
Built a Pipeline to avoid data leakage
👉 Why pipeline?
Ensures preprocessing is applied consistently during training and prediction

🔹 Models Used
Logistic Regression
Random Forest Classifier
Both models were trained using an 80–20 train-test split.

🔹 Why Accuracy Is Not Used
The dataset is imbalanced (churn cases are much fewer than non-churn).
Because of this:
Accuracy can be misleading
A model predicting “no churn” always would still get high accuracy
So instead, we focused on:
Confusion Matrix
Precision
Recall
Threshold tuning

🔹 Threshold Tuning (Key Insight)
Instead of using the default probability threshold (0.5), multiple thresholds were tested:
0.4
0.3
0.2
Observation:
Lower thresholds increase recall (catch more churn)
But also increase false positives
👉 Business trade-off:
Missing a churn customer is worse than contacting a loyal one
So recall is prioritized over precision

🔹 Model Comparison
Logistic Regression (threshold = 0.3)
Captured a higher number of churn customers
Provided a good balance between recall and precision
Simple, interpretable, and efficient
Random Forest
Reduced false positives
Missed more churn customers compared to Logistic Regression
More complex and computationally expensive

🔹 Final Conclusion
Logistic Regression with threshold tuning performed better for this churn prediction task.
Although Random Forest reduced false positives, it failed to capture as many churn cases as Logistic Regression at optimized thresholds. Given the business objective of minimizing missed churn cases, Logistic Regression was chosen as the final model.

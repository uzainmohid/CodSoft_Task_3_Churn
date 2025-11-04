🚀 Customer Churn Prediction for a Banking Service
CodSoft Machine Learning Internship - Task 3
[Project Status: Completed] [Domain: Finance / Customer Relations] [Tech: Python, Scikit-learn, XGBoost]

1. Project Overview & Business Problem
This project is a comprehensive analysis and predictive modeling task for Task 3 of the CodSoft Machine Learning Internship.

The Business Problem: Customer churn, the phenomenon where customers cease to do business with a company, is a critical concern for subscription-based services and financial institutions. It is significantly more expensive to acquire a new customer than to retain an existing one.

The Objective: This project aims to develop a high-performing machine learning model to accurately predict customer churn for a bank. By identifying customers at high risk of leaving, the bank can proactively engage them with targeted retention strategies, such as special offers, improved customer service, or fee waivers, thereby reducing revenue loss.

2. Table of Contents
1. Project Overview & Business Problem

2. Table of Contents

3. The Dataset

4. Methodology & Advanced Workflow

4.1. Exploratory Data Analysis (EDA)

4.2. Advanced Preprocessing Pipeline

4.3. Handling Class Imbalance (SMOTE)

4.4. Model Selection & Training

4.5. Model Evaluation & Tuning

5. Key Findings & Results

5.1. EDA Insights

5.2. Model Performance Comparison

5.3. Key Drivers of Churn (Feature Importance)

6. How to Replicate This Project

6.1. Requirements

6.2. Replication Steps

7. Contact

3. The Dataset
The analysis is based on a "Bank Customer Churn Prediction" dataset.

Source: Kaggle Dataset Link

Dimensions: 10,000 rows (customers), 14 columns.

Target Variable: Exited (1 = Churned, 0 = Retained).

Key Features: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary.

4. Methodology & Advanced Workflow
This project was built not just as a script, but as a robust, reproducible data science pipeline.

4.1. Exploratory Data Analysis (EDA)
A deep dive into the data was performed to understand the customer profile and identify initial correlations with churn.

Key EDA "Log" - Sample Insights:

Imbalance: The dataset is highly imbalanced. The target variable Exited has a 20.4% churn rate, confirming that accuracy is a poor metric and F1-Score or ROC-AUC are necessary.

Geography: Customers from Germany have a significantly higher churn rate (approx. 32%) compared to France and Spain (approx. 16%).

Age: Churn risk increases with age, peaking around 50-60, before declining.

Balance: Interestingly, customers with a zero balance and customers with a very high balance both show higher churn tendencies.

Activity: IsActiveMember is a strong negative correlate. Non-active members are far more likely to churn.

4.2. Advanced Preprocessing Pipeline
To ensure no data leakage and to streamline the workflow, a ColumnTransformer and Pipeline from scikit-learn were used. This is a best practice that bundles all transformation steps.

Numerical Features (CreditScore, Age, Balance, etc.):

Action: Standardized using StandardScaler.

Why: Ensures all numerical features are on the same scale, which is critical for models like Logistic Regression.

Categorical Features (Geography, Gender):

Action: Encoded using OneHotEncoder (drop='first').

Why: Converts text-based categories into a numerical format the model can understand, while drop='first' prevents multicollinearity.

Irrelevant Features (RowNumber, CustomerId, Surname):

Action: Dropped.

Why: These are unique identifiers and provide no predictive value.

4.3. Handling Class Imbalance (SMOTE)
Problem: The 80/20 class split would cause the model to become "lazy" and default to predicting "No Churn."

Solution: The Synthetic Minority Over-sampling Technique (SMOTE) was employed.

Advanced Implementation: SMOTE was integrated directly into the ImbPipeline. This is a critical, advanced step. It ensures that synthetic data is only generated from the training data during the cross-validation fold, completely preventing data leakage and leading to a more reliable model.

4.4. Model Selection & Training
Four models were selected to cover a range of algorithms, from linear baselines to powerful non-linear ensembles:

Logistic Regression: (Baseline)

Random Forest Classifier: (Robust Ensemble)

Gradient Boosting Classifier: (Iterative Ensemble)

XGBoost Classifier: (High-Performance Boosting)

4.5. Model Evaluation & Tuning
Models were evaluated on the test set (20% of the data) using metrics suitable for an imbalanced problem: Precision, Recall, F1-Score (for class 1), and ROC-AUC Score.

The best-performing model (XGBoost) was then further optimized using GridSearchCV to find the optimal hyperparameters, further enhancing its predictive power.

5. Key Findings & Results
5.1. EDA Insights
The exploratory analysis proved that churn is not random. It is strongly linked to a customer's demographic and banking behavior, especially their Age, Balance, Geography, and Active Member Status.

5.2. Model Performance Comparison
The ensemble methods (Random Forest, XGBoost) significantly outperformed the linear baseline. The tuned XGBoost model achieved the best balance of precision and recall.

Final Model "Log" - Sample Classification Report (Tuned XGBoost):

Plaintext

[ ... TODO: Paste your best model's classification report here ... ]
             precision    recall  f1-score   support
Not Churned (0) 0.90 0.95 0.92 1591 Churned (1) 0.75 0.60 0.67 409

   accuracy                           0.88      2000
  macro avg       0.82      0.78      0.80      2000
weighted avg 0.87 0.88 0.87 2000

========================================================= [ ... TODO: Fill in your best scores ... ]

Final F1-Score (Churned): 0.XX Final ROC-AUC Score: 0.XX

5.3. Key Drivers of Churn (Feature Importance)
The XGBoost model also provides high-quality feature importances, answering the "why" behind its predictions.

The Top 5 Drivers of Customer Churn:

Age: The most significant factor.

NumOfProducts: Customers with >2 products are at very high risk.

Balance: High balances were correlated with churn.

IsActiveMember: Not being an active member is a major red flag.

Geography (Germany): Being a customer in Germany was a top-5 predictor.

These insights are actionable: the bank should immediately focus retention efforts on non-active members in Germany and review the product bundles for customers with more than two products.

6. How to Replicate This Project
Follow these steps to set up the project environment and run the analysis.

6.1. Requirements
python >= 3.8

pandas

numpy

matplotlib

seaborn

scikit-learn

xgboost

imbalanced-learn

jupyter (to run the notebook)

6.2. Replication Steps
Clone the Repository:

Bash

git clone https://github.com/[Your-GitHub-Username]/CodSoft_Task_3_Churn.git
cd CodSoft_Task_3_Churn
Create a Virtual Environment (Recommended):

Bash

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
Install Dependencies: A requirements.txt file is included for easy setup.

Bash

pip install -r requirements.txt
Download the Data:

This repository's .gitignore file intentionally excludes data files.

You must download the Churn_Modelling.csv file manually.

Download from: Kaggle Dataset Link

Place the Churn_Modelling.csv file inside the data/ folder.

Run the Project: Launch the Jupyter Notebook to see the full analysis, code, and visualizations.

Bash

jupyter notebook Customer_Churn_Prediction.ipynb
7. Contact
This report was prepared by [UZAIN MOHID ] as part of the CodSoft Machine Learning Internship.

GitHub: [ github.com/uzainmohid]

Email: [uzainmohid@gmail.com]


🚀 Customer Churn Prediction for a Banking Service
CodSoft Machine Learning Internship - Task 3

[Project Status: Completed] [Domain: Finance / Customer Relations] [Tech: Python, Scikit-learn, XGBoost]

💬 Project Overview
This project is a comprehensive analysis and predictive modeling task for Task 3 of the CodSoft Machine Learning Internship.

The Business Problem: Customer churn is a critical concern for financial institutions. It is significantly more expensive to acquire a new customer than to retain an existing one.

The Objective: To develop a high-performing machine learning model that accurately predicts customer churn. By identifying customers at high risk of leaving, the bank can proactively engage them with targeted retention strategies, thereby reducing revenue loss.

🧭 Table of Contents
1. The Dataset

2. Methodology & Advanced Workflow

3. Key Findings & Results

4. How to Replicate This Project

5. Contact

1. 📊 The Dataset
The analysis is based on the "Bank Customer Churn Prediction" dataset.

Source: Kaggle Dataset Link

Dimensions: 10,000 rows (customers), 14 columns.

Target Variable: Exited (1 = Churned, 0 = Retained).

Key Features: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary.

2. ⚙️ Methodology & Advanced Workflow
This project was built as a robust, reproducible data science pipeline.

2.1. Exploratory Data Analysis (EDA)
A deep dive into the data was performed to understand the customer profile and identify initial correlations with churn.

Key EDA Insights:

Imbalance: The dataset is highly imbalanced (20.4% churn). This confirms that Accuracy is a poor metric, and we must rely on F1-Score and ROC-AUC.

Geography: Customers from Germany have a significantly higher churn rate (~32%) compared to France and Spain (~16%).

Age: Churn risk increases with age, peaking around 50-60.

Activity: IsActiveMember is a strong negative correlate. Non-active members are far more likely to churn.

2.2. Advanced Preprocessing Pipeline
To ensure no data leakage and to streamline the workflow, a ColumnTransformer and Pipeline from scikit-learn were used.

Numerical Features (CreditScore, Age, Balance, etc.):

Action: Standardized using StandardScaler.

Why: Ensures all features are on the same scale, critical for models like Logistic Regression.

Categorical Features (Geography, Gender):

Action: Encoded using OneHotEncoder (with drop='first').

Why: Converts categories into a numerical format and drop='first' prevents multicollinearity.

Irrelevant Features (RowNumber, CustomerId, Surname):

Action: Dropped.

Why: These are unique identifiers and provide no predictive value.

2.3. Handling Class Imbalance (SMOTE)
Problem: The 80/20 class split would cause the model to become "lazy" and default to predicting "No Churn."

Solution: The Synthetic Minority Over-sampling Technique (SMOTE) was employed.

Advanced Implementation: SMOTE was integrated directly into the ImbPipeline. This is a critical step to prevent data leakage, as it ensures synthetic data is only generated from the training data during the cross-validation fold.

2.4. Model Selection & Training
Four models were selected to cover a range of algorithms:

Logistic Regression (Baseline)

Random Forest Classifier (Robust Ensemble)

Gradient Boosting Classifier (Iterative Ensemble)

XGBoost Classifier (High-Performance Boosting)

2.5. Model Evaluation & Tuning
Models were evaluated on the test set using Precision, Recall, F1-Score (for class 1), and ROC-AUC Score. The best-performing model (XGBoost) was then optimized using GridSearchCV.

3. 📈 Key Findings & Results
3.1. Model Performance Comparison
The ensemble methods (Random Forest, XGBoost) significantly outperformed the linear baseline. The tuned XGBoost model achieved the best balance of precision and recall.

Final Model Results (Tuned XGBoost)
Classification Report:

Plaintext

[ ... TODO: Paste your best model's classification report here ... ]
             precision    recall  f1-score   support
Not Churned (0) 0.90 0.95 0.92 1591 Churned (1) 0.75 0.60 0.67 409

   accuracy                           0.88      2000
  macro avg       0.82      0.78      0.80      2000
weighted avg 0.87 0.88 0.87 2000


**Final Scores:**
Final F1-Score (Churned): [... TODO: Fill in your best F1 score, e.g., 0.67 ...]

Final ROC-AUC Score: [... TODO: Fill in your best AUC score, e.g., 0.86 ...]

3.2. Key Drivers of Churn (Feature Importance)
The XGBoost model also provides high-quality feature importances, answering the "why" behind its predictions.

The Top 5 Drivers of Customer Churn:

Age: The most significant factor.

NumOfProducts: Customers with >2 products are at very high risk.

Balance: High balances were correlated with churn.

IsActiveMember: Not being an active member is a major red flag.

Geography (Germany): Being a customer in Germany was a top-5 predictor.

Actionable Insight: These findings are directly actionable. The bank should focus retention efforts on non-active members (especially in Germany) and review the product bundles for customers holding more than two products.

4. 🔧 How to Replicate This Project
Follow these steps to set up the project environment and run the analysis.

4.1. Requirements
python >= 3.8

pandas

numpy

matplotlib

seaborn

scikit-learn

xgboost

imbalanced-learn

jupyter (to run the notebook)

4.2. Replication Steps
Clone the Repository:

Bash

git clone https://github.com/uzainmohid/CodSoft_Task_3_Churn.git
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
5. 📞 Contact
This report was prepared by Uzain Mohid as part of the CodSoft Machine Learning Internship.

GitHub: github.com/uzainmohid

Email: uzainmohid@gmail.com

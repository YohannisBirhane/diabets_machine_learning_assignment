
# Question 1: Diabetes Glycosylated Hemoglobin (GlyHb) Regression Analysis

## 1. Introduction

The objective of this study is to develop and evaluate machine learning regression models to predict Glycosylated Hemoglobin (GlyHb) levels using patient health-related information.

The study compares 12 regression algorithms to identify the model that provides the best prediction performance.

### Research Questions

- **RQ1:** Which prediction model performs best for predicting GlyHb?
- **RQ2:** What are the key factors associated with GlyHb?

## 2. Dataset Description

The dataset was obtained from:

https://hbiostat.org/data/repo/diabetes.csv

The original dataset contains:

- Total observations: 403
- Total features: 19
- Target variable: `glyhb`

The target variable, `glyhb`, represents Glycosylated Hemoglobin concentration.

### 2.1 Dataset Preparation

The following preparation steps were performed:

1. Downloaded the dataset from the provided URL.
2. Saved the original dataset as `data/diabetes.csv`.
3. Inspected the dataset using `head()`, `info()`, and `describe()`.
4. Checked missing values.
5. Removed 13 observations with missing GlyHb values.
6. Removed `bp.2s` and `bp.2d` because they contained many missing values.
7. Saved the prepared dataset as `data/diabetes_prepared.csv`.

After preparation, the dataset contained:

- Observations: 390
- Columns: 17

## 3. Data Preprocessing

The following preprocessing techniques were applied.

### 3.1 Handling Missing Values

Missing values in numerical features were handled using median imputation.

Missing values in categorical features were handled using most-frequent-value imputation.

### 3.2 Feature and Target Separation

The target variable was:

- `glyhb`

The input features included:

- Cholesterol (`chol`)
- Stable glucose (`stab.glu`)
- HDL
- Ratio
- Location
- Age
- Gender
- Height
- Weight
- Frame
- Systolic blood pressure (`bp.1s`)
- Diastolic blood pressure (`bp.1d`)
- Waist
- Hip
- Time after meal (`time.ppn`)

The `id` column was excluded because it is an identifier rather than a meaningful predictive feature.

### 3.3 Train-Test Splitting

The dataset was divided into training and testing sets.

- Training data: 80% (312 observations)
- Testing data: 20% (78 observations)
- Random state: 42

### 3.4 Feature Transformation

The following transformations were applied:

- Numerical features: Median imputation and StandardScaler.
- Categorical features: Most-frequent imputation and OneHotEncoder.

After transformation:

- Training features: 312 × 19
- Testing features: 78 × 19

The preprocessing pipeline was fitted using training data and then applied to testing data.

## 4. Regression Model Development

Twelve regression algorithms were implemented and evaluated:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. ElasticNet Regression
5. K-Nearest Neighbors (KNN) Regression
6. Decision Tree Regression
7. Random Forest Regression
8. XGBoost Regression
9. CatBoost Regression
10. AdaBoost Regression
11. Gradient Boosting Regression
12. Support Vector Regression (SVR)

## 5. Model Evaluation Metrics

The models were evaluated using four regression metrics.

### 5.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values. Lower values indicate better performance.

### 5.2 Mean Squared Error (MSE)

MSE measures the average squared prediction error. Lower values indicate better performance.

### 5.3 Root Mean Squared Error (RMSE)

RMSE is the square root of MSE. It measures prediction error in the same unit as the target variable.

### 5.4 R-Squared (R²)

R² measures how much variation in the target variable is explained by the model. Higher values generally indicate better performance.

## 6. Model Evaluation and Comparison

The following table presents the results obtained from the test dataset.

| No. | Regression Model | MAE | MSE | RMSE | R² |
|---:|---|---:|---:|---:|---:|
| 1 | Linear Regression | 1.0205 | 3.3529 | 1.8311 | 0.4972 |
| 2 | Ridge Regression | 1.0209 | 3.3538 | 1.8313 | 0.4970 |
| 3 | Lasso Regression | 1.0148 | 3.2851 | 1.8125 | 0.5073 |
| 4 | ElasticNet Regression | 1.0171 | 3.3196 | 1.8220 | 0.5022 |
| 5 | KNN Regression | 1.1891 | 3.9750 | 1.9937 | 0.4039 |
| 6 | Decision Tree Regression | 1.3037 | 4.3390 | 2.0830 | 0.3493 |
| 7 | Random Forest Regression | 1.0086 | 3.1028 | 1.7615 | 0.5347 |
| 8 | XGBoost Regression | 1.0391 | 3.2822 | 1.8117 | 0.5078 |
| 9 | CatBoost Regression | 0.9750 | 3.0623 | 1.7499 | 0.5407 |
| 10 | AdaBoost Regression | 1.0166 | 3.1679 | 1.7799 | 0.5249 |
| 11 | Gradient Boosting Regression | 1.0345 | 3.1448 | 1.7734 | 0.5284 |
| 12 | Support Vector Regression | 1.1026 | 3.9975 | 1.9994 | 0.4005 |

## 7. Best Model Selection

Based on the experimental results, CatBoost Regression achieved the best overall performance among the 12 evaluated models.

### 7.1 CatBoost Results

- MAE: 0.9750
- MSE: 3.0623
- RMSE: 1.7499
- R²: 0.5407

### 7.2 Interpretation

CatBoost achieved the lowest MAE, the lowest MSE, the lowest RMSE, and the highest R² score among the evaluated models.

Its R² score of 0.5407 indicates that the model explains approximately 54.07% of the variation in GlyHb values in the test dataset.

Therefore, CatBoost was selected as the best-performing regression model in this experiment.

## 8. Feature Importance Analysis

Feature importance analysis was performed using the selected CatBoost Regression model to identify the most influential input variables for predicting GlyHb.

### 8.1 Feature Importance Results

| Rank | Feature | Importance (%) |
|---:|---|---:|
| 1 | Stable Glucose (`stab.glu`) | 75.8793 |
| 2 | Age | 5.6944 |
| 3 | Time after meal (`time.ppn`) | 4.4921 |
| 4 | Cholesterol (`chol`) | 3.5641 |
| 5 | Height | 1.9370 |
| 6 | Hip | 1.5924 |
| 7 | Waist | 1.3837 |
| 8 | Ratio | 1.3213 |
| 9 | Systolic Blood Pressure (`bp.1s`) | 0.8901 |
| 10 | Weight | 0.7885 |
| 11 | HDL (`hdl`) | 0.6374 |
| 12 | Diastolic Blood Pressure (`bp.1d`) | 0.6063 |
| 13 | Large Frame (`frame_large`) | 0.5023 |
| 14 | Small Frame (`frame_small`) | 0.2541 |
| 15 | Medium Frame (`frame_medium`) | 0.2196 |
| 16 | Louisa Location (`location_Louisa`) | 0.1414 |
| 17 | Buckingham Location (`location_Buckingham`) | 0.0960 |
| 18 | Female Gender (`gender_female`) | 0.0000 |
| 19 | Male Gender (`gender_male`) | 0.0000 |

### 8.2 Interpretation

The results indicate that stable glucose is the most influential feature, contributing approximately 75.88% of the model's feature importance.

Age and time after meal are the second and third most influential features, contributing approximately 5.69% and 4.49%, respectively.

Cholesterol also contributes to GlyHb prediction. Gender received zero feature importance in this fitted model.

These results describe the model's predictive behavior and do not establish causal relationships.

## 9. Research Question Answers

### RQ1: Which prediction model performs best for predicting GlyHb?

CatBoost Regression performed best among the 12 evaluated regression models, achieving an R² score of 0.5407, MAE of 0.9750, and RMSE of 1.7499.

### RQ2: What are the key factors associated with GlyHb?

Based on CatBoost feature importance analysis, stable glucose (`stab.glu`) is the most influential predictive feature, followed by age, time after meal, and cholesterol.

Therefore, stable glucose is the strongest predictor of GlyHb in the evaluated model.

## 10. Conclusion

This study developed and evaluated 12 machine learning regression models to predict Glycosylated Hemoglobin (GlyHb) levels.

The dataset was preprocessed by handling missing values, separating input features and the target variable, splitting the data into training and testing sets, and applying feature transformations.

The experimental results showed that CatBoost Regression achieved the best performance, with an R² score of 0.5407 and an MAE of 0.9750.

Feature importance analysis identified stable glucose as the most influential predictive feature, followed by age, time after meal, and cholesterol.

The findings demonstrate that machine learning models can be used to predict GlyHb levels from patient health-related features. However, the results represent predictive associations and do not establish medical causation.

**Note:** This analysis is for educational and research purposes only and does not replace professional medical advice.

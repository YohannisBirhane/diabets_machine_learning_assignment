# Question 2: Diabetes Classification Using Machine Learning Classification Models

## 1. Introduction

The objective of this study is to develop and evaluate machine learning classification models for predicting diabetes status using patient health-related information.

The study compares nine classification algorithms to identify the model that provides the best classification performance. It also investigates the important features that contribute to predicting the diabetes classification.

### Research Questions

- **RQ1:** Which classification model provides the best performance for predicting diabetes?
- **RQ2:** What are the important health-related factors associated with the predicted diabetes classification?

## 2. Dataset Description

The dataset was obtained from:

https://hbiostat.org/data/repo/diabetes.csv

The original dataset contains 403 patient records and 19 columns, including demographic and health-related information.

Important features include:

- Cholesterol (`chol`)
- Stabilized glucose (`stab.glu`)
- HDL cholesterol (`hdl`)
- Glycosylated hemoglobin (`glyhb`)
- Age (`age`)
- Gender (`gender`)
- Height (`height`)
- Weight (`weight`)
- Blood pressure (`bp.1s`, `bp.1d`)
- Waist and hip measurements (`waist`, `hip`)

### Target Variable Creation

The original dataset does not contain an independent diabetes diagnosis column. Therefore, a binary classification target was created using the Glycosylated Hemoglobin (GlyHb) value.

```python
df["diabetes"] = (df["glyhb"] > 7.0).astype(int)
```

The target classes are:

- **0:** Non-diabetes group (GlyHb ≤ 7.0)
- **1:** Diabetes group (GlyHb > 7.0)

This is an operational classification label based on a GlyHb threshold, not an independently verified medical diagnosis.

## 3. Data Preprocessing

The following preprocessing operations were performed:

1. Downloaded the dataset from the provided URL.
2. Loaded the dataset using Pandas.
3. Inspected the first five records, column names, data types, statistical summary, and missing values.
4. Removed records with missing GlyHb values.
5. Removed `bp.2s` and `bp.2d` because they contained many missing values.
6. Created the binary diabetes target variable.
7. Removed `id` and `glyhb` from the input features to avoid target leakage.

After preprocessing:

- Original dataset: 403 records and 19 columns.
- Prepared dataset: 390 records and 17 columns.
- Input features: 15.
- Target variable: 1.

### Class Distribution

| Class | Description | Records |
|---|---|---:|
| 0 | Non-diabetes group | 330 |
| 1 | Diabetes group | 60 |
| Total | | 390 |

The dataset is imbalanced because the non-diabetes group contains more records than the diabetes group.

## 4. Train-Test Splitting

The dataset was divided into training and testing sets using an 80:20 ratio.

The `stratify=y` parameter was used to preserve the class distribution in both sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

| Dataset | Records |
|---|---:|
| Training set | 312 |
| Testing set | 78 |
| Total | 390 |

Training class distribution:

- Non-diabetes: 264
- Diabetes: 48

Testing class distribution:

- Non-diabetes: 66
- Diabetes: 12

## 5. Feature Transformation

Feature transformation was performed to prepare the data for machine learning algorithms.

### Numerical Features

Numerical features were processed using:

- Median imputation to handle missing values.
- StandardScaler to standardize numerical values.

### Categorical Features

Categorical features were processed using:

- Most frequent value imputation.
- OneHotEncoder to convert categorical values into numerical representations.

The features were processed using Scikit-learn's ColumnTransformer and Pipeline.

After transformation:

- Training data shape: (312, 19)
- Testing data shape: (78, 19)

## 6. Classification Algorithms

Nine machine learning classification algorithms were implemented and evaluated.

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Classifier (SVC)
6. XGBoost
7. CatBoost
8. AdaBoost
9. Gradient Boosting

All models were trained using the transformed training data and evaluated using the same testing data.

## 7. Model Evaluation Metrics

The following evaluation metrics were used:

- **Accuracy:** Measures the proportion of all predictions that are correct.
- **Precision:** Measures how many predicted positive cases are actually positive.
- **Recall:** Measures how many actual positive cases are correctly identified.
- **F1-score:** Represents the balance between precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.

Because the dataset is imbalanced, precision, recall, F1-score, and ROC-AUC were also considered rather than relying only on accuracy.

## 8. Classification Model Comparison

The following table presents the actual evaluation results obtained from the nine classification algorithms.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| CatBoost | 0.8974 | 0.6250 | 0.8333 | 0.7143 | 0.9369 |
| Random Forest | 0.8846 | 0.6154 | 0.6667 | 0.6400 | 0.9381 |
| Gradient Boosting | 0.8846 | 0.6667 | 0.5000 | 0.5714 | 0.9255 |
| Logistic Regression | 0.8077 | 0.4211 | 0.6667 | 0.5161 | 0.8687 |
| KNN Classifier | 0.8974 | 1.0000 | 0.3333 | 0.5000 | 0.7235 |
| XGBoost | 0.8462 | 0.5000 | 0.5000 | 0.5000 | 0.9154 |
| Decision Tree | 0.8205 | 0.4375 | 0.5833 | 0.5000 | 0.7235 |
| SVC | 0.8077 | 0.4118 | 0.5833 | 0.4828 | 0.8725 |
| AdaBoost | 0.8333 | 0.4286 | 0.2500 | 0.3158 | 0.9091 |

## 9. Best Classification Model

Based on the comparison, CatBoost achieved the highest F1-score and recall among the tested models.

Its performance was:

| Metric | Value |
|---|---:|
| Accuracy | 89.74% |
| Precision | 62.50% |
| Recall | 83.33% |
| F1-score | 71.43% |
| ROC-AUC | 93.69% |

CatBoost was selected as the best model because it provides a good balance between precision and recall and identifies a high proportion of positive diabetes classification cases.

Random Forest achieved a slightly higher ROC-AUC of 93.81%, compared with CatBoost's 93.69%. Therefore, CatBoost is the best model by F1-score, while Random Forest has the highest ROC-AUC.

## 10. Confusion Matrix Analysis

The confusion matrix for the CatBoost model is:

```text
[[60  6]
 [ 2 10]]
```

| Actual / Predicted | Non-diabetes | Diabetes |
|---|---:|---:|
| Non-diabetes | 60 | 6 |
| Diabetes | 2 | 10 |

Interpretation:

- True Negative (TN): 60 records were correctly classified as non-diabetes.
- False Positive (FP): 6 records were incorrectly classified as diabetes.
- False Negative (FN): 2 diabetes-classified records were missed.
- True Positive (TP): 10 records were correctly classified as diabetes.

The model correctly identified 10 out of 12 positive cases, resulting in a recall of 83.33%.

## 11. Feature Importance Analysis

Feature importance was calculated using the trained CatBoost classifier to identify the most influential input features.

### Top 10 Important Features

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | stab.glu | 48.3485 |
| 2 | age | 9.2455 |
| 3 | chol | 6.4730 |
| 4 | bp.1s | 6.3218 |
| 5 | waist | 4.6341 |
| 6 | height | 3.8734 |
| 7 | time.ppn | 3.7629 |
| 8 | bp.1d | 3.5054 |
| 9 | weight | 2.7646 |
| 10 | ratio | 2.2856 |

The results indicate that `stab.glu` is the most influential feature in the CatBoost classification model, followed by age, cholesterol, and systolic blood pressure.

These values represent the model's relative predictive importance. They do not establish that the features cause diabetes.

## 12. Discussion of Research Questions

### RQ1: Which classification model provides the best performance for predicting diabetes?

CatBoost achieved the best overall F1-score of 71.43%, with an accuracy of 89.74% and recall of 83.33%.

Therefore, CatBoost was selected as the best-performing model based on the balance between precision and recall.

Random Forest achieved the highest ROC-AUC of 93.81%, indicating slightly better class discrimination according to that metric.

### RQ2: What are the important health-related factors associated with the predicted diabetes classification?

According to the CatBoost feature importance results, the most influential features were:

1. Stabilized glucose (`stab.glu`)
2. Age (`age`)
3. Cholesterol (`chol`)
4. Systolic blood pressure (`bp.1s`)
5. Waist measurement (`waist`)

These features contributed most to the model's predictions. However, their importance does not demonstrate a causal relationship with diabetes.

## 13. Conclusion

This study developed and evaluated nine machine

# ==========================================
# IMPORT LIBRARIES
# ==========================================
from sklearn.model_selection import train_test_split
import joblib

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# STEP 1: READ DATA FROM URL AND SAVE LOCALLY
# ==========================================

url = "https://hbiostat.org/data/repo/diabetes.csv"

df = pd.read_csv(url)

df.to_csv("data/diabetes.csv", index=False)

print("Dataset downloaded and saved successfully!")

# ==========================================
# STEP 2: LOAD SAVED DATA
# ==========================================

df = pd.read_csv("data/diabetes.csv")

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# STEP 3: INSPECT DATA
# ==========================================

print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

# ==========================================
# STEP 4: HANDLE MISSING VALUES
# ==========================================

# Remove records with missing GlyHb values
df = df.dropna(subset=["glyhb"])

# Remove columns that are entirely missing
df = df.drop(columns=["bp.2s", "bp.2d"])

print("\nDataset after handling missing values:")
print("Dataset shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

# Save prepared dataset
df.to_csv("data/diabetes_prepared.csv", index=False)

# ==========================================
# STEP 5: CREATE CLASSIFICATION TARGET
# ==========================================

# 0 = Non-diabetes
# 1 = Diabetes (GlyHb > 7.0)

df["diabetes"] = (df["glyhb"] > 7.0).astype(int)

print("\nDiabetes class distribution:")
print(df["diabetes"].value_counts())

# ==========================================
# STEP 6: SEPARATE FEATURES AND TARGET
# ==========================================

# Exclude ID, GlyHb, and diabetes target from features
X = df.drop(columns=["id", "glyhb", "diabetes"])

# Classification target
y = df["diabetes"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget variable:")
print(y.name)

print("\nSTEP 1: DATA PREPROCESSING COMPLETED!")



# ==========================================
# STEP 2: TRAIN-TEST SPLIT
# ==========================================


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT RESULTS")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())



# ==========================================
# STEP 3: FEATURE TRANSFORMATION
# ==========================================



# Identify numerical and categorical features

numerical_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

# Numerical preprocessing

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine transformations

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Fit using training data only

X_train_transformed = preprocessor.fit_transform(X_train)

# Transform testing data

X_test_transformed = preprocessor.transform(X_test)

print("\nFEATURE TRANSFORMATION COMPLETED!")

print("Transformed X_train shape:", X_train_transformed.shape)
print("Transformed X_test shape:", X_test_transformed.shape)

print("\nTransformed feature names:")
print(preprocessor.get_feature_names_out())



# ==========================================
# STEP 4: TRAIN CLASSIFICATION MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "KNN Classifier": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    ),

    "SVC": SVC(
        probability=True,
        class_weight="balanced",
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        scale_pos_weight=5.5,
        eval_metric="logloss",
        random_state=42
    ),

    "CatBoost": CatBoostClassifier(
        iterations=200,
        learning_rate=0.05,
        depth=4,
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42
    ),

    "AdaBoost": AdaBoostClassifier(
        n_estimators=100,
        learning_rate=0.5,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

# ==========================================
# STEP 5: TRAIN AND EVALUATE MODELS
# ==========================================

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train_transformed, y_train)

    # Predict classes
    y_pred = model.predict(X_test_transformed)

    # Predict probabilities
    y_prob = model.predict_proba(X_test_transformed)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    print(f"{name} completed!")

# ==========================================
# DISPLAY MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-Score",
    ascending=False
)

print("\nCLASSIFICATION MODEL COMPARISON")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "results/classification_results.csv",
    index=False
)

print("\nClassification results saved successfully!")

# ==========================================
# SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

print("\nBEST CLASSIFICATION MODEL:")
print(best_model_name)

print("\nBest Model Performance:")
print(results_df.iloc[0])

print("\nSTEP 4: MODEL TRAINING AND EVALUATION COMPLETED!")



# ==========================================
# STEP 5: MODEL INTERPRETATION
# ==========================================

# Select the trained CatBoost model
best_model = models["CatBoost"]

# Make predictions
y_pred = best_model.predict(X_test_transformed)

# ==========================================
# 1. CLASSIFICATION REPORT
# ==========================================

print("\nCATBOOST CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Non-diabetes", "Diabetes"],
    zero_division=0
))

# ==========================================
# 2. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-diabetes", "Diabetes"]
)

disp.plot()
plt.title("CatBoost Confusion Matrix")
plt.tight_layout()
plt.savefig("results/catboost_confusion_matrix.png")
plt.show()

# ==========================================
# 3. CATBOOST FEATURE IMPORTANCE
# ==========================================

feature_importance = best_model.get_feature_importance()

feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nCATBOOST FEATURE IMPORTANCE:")
print(importance_df.to_string(index=False))

# Save feature importance
importance_df.to_csv(
    "results/catboost_classification_feature_importance.csv",
    index=False
)

# ==========================================
# 4. VISUALIZE TOP 10 FEATURES
# ==========================================

top_features = importance_df.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 10 Diabetes Classification Risk Factors")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "results/catboost_classification_feature_importance.png"
)

plt.show()

print("\nSTEP 5: MODEL INTERPRETATION COMPLETED!")


# Save the best classification model
joblib.dump(
    models["CatBoost"],
    "models/best_classification_model.pkl"
)

# Save classification preprocessor
joblib.dump(
    preprocessor,
    "models/classification_preprocessor.pkl"
)

print("Classification model saved successfully!")
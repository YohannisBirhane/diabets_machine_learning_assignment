
# ==========================================
# IMPORT LIBRARIES
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# ==========================================
# STEP 1: DOWNLOAD DATASET
# ==========================================

url = "https://hbiostat.org/data/repo/diabetes.csv"

df = pd.read_csv(url)

df.to_csv("data/diabetes.csv", index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# STEP 2: EXPLORE DATASET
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
# STEP 3: PREPARE DATASET
# ==========================================

# Remove rows where the target variable is missing
df = df.dropna(subset=["glyhb"])

# Remove columns with too many missing values
df = df.drop(columns=["bp.2s", "bp.2d"])

# Save prepared dataset
df.to_csv("data/diabetes_prepared.csv", index=False)

print("\nPrepared dataset shape:", df.shape)
print("\nRemaining missing values:")
print(df.isnull().sum())


# ==========================================
# STEP 4: SEPARATE FEATURES AND TARGET
# ==========================================

# Remove ID and target columns from features
X = df.drop(columns=["id", "glyhb"])

# Target variable
y = df["glyhb"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget variable:")
print(y.name)


# ==========================================
# STEP 5: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining and testing results:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# ==========================================
# STEP 6: FEATURE TRANSFORMATION
# ==========================================

# Identify numerical and categorical columns
numerical_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = ["location", "gender", "frame"]

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)


# Numerical preprocessing pipeline
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical preprocessing pipeline
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# Fit on training data and transform training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform testing data using the fitted preprocessor
X_test_transformed = preprocessor.transform(X_test)


# Display transformation results
print("\nFeature transformation completed!")

print("Transformed X_train shape:", X_train_transformed.shape)
print("Transformed X_test shape:", X_test_transformed.shape)

print("\nTransformed feature names:")
print(preprocessor.get_feature_names_out())

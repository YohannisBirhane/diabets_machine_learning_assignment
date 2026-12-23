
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

from pathlib import Path

url = "https://hbiostat.org/data/repo/diabetes.csv"
_local_raw = Path(__file__).resolve().parent.parent / "data" / "diabetes.csv"

if _local_raw.exists():
    df = pd.read_csv(_local_raw)
else:
    df = pd.read_csv(url)
    _local_raw.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_local_raw, index=False)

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
df.to_csv(_local_raw.parent / "diabetes_prepared.csv", index=False)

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


def clean_diabetes_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows missing target 'glyhb' and drop sparse bp.2s/bp.2d columns."""
    cleaned = raw_df.dropna(subset=["glyhb"]).copy()
    cleaned = cleaned.drop(columns=["bp.2s", "bp.2d"], errors="ignore")
    return cleaned


def separate_regression_features_target(cleaned_df: pd.DataFrame):
    """Separate regression features X and target y ('glyhb')."""
    X = cleaned_df.drop(columns=["id", "glyhb"], errors="ignore")
    y = cleaned_df["glyhb"]
    return X, y


def identify_feature_types(X: pd.DataFrame):
    """Return lists of numerical and categorical column names."""
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
    return num_cols, cat_cols


def split_train_test(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Split features and target into train and test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric scaling and categorical encoding."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )

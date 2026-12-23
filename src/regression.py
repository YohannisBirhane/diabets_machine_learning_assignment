
# ==========================================
# IMPORT LIBRARIES
# ==========================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.linear_model import ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

from src.config import PROJECT_ROOT
from src.preprocessing import (
    X_train_transformed,
    X_test_transformed,
    y_train,
    y_test,
    preprocessor
)


# ==========================================
# Q1: LINEAR REGRESSION
# ==========================================

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train_transformed, y_train)

# Make predictions
y_pred = model.predict(X_test_transformed)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

# Display results
print("\nLINEAR REGRESSION RESULTS")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)



# ==========================================
# RIDGE REGRESSION
# ==========================================



# Create Ridge Regression model
ridge_model = Ridge(alpha=1.0)

# Train the model
ridge_model.fit(X_train_transformed, y_train)

# Make predictions
ridge_pred = ridge_model.predict(X_test_transformed)

# Evaluate the model
ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_rmse = ridge_mse ** 0.5
ridge_r2 = r2_score(y_test, ridge_pred)

# Display results
print("\nRIDGE REGRESSION RESULTS")

print("MAE:", ridge_mae)
print("MSE:", ridge_mse)
print("RMSE:", ridge_rmse)
print("R2 Score:", ridge_r2)



# ==========================================
# LASSO REGRESSION
# ==========================================



# Create Lasso Regression model
lasso_model = Lasso(alpha=0.01, max_iter=10000)

# Train the model
lasso_model.fit(X_train_transformed, y_train)

# Make predictions
lasso_pred = lasso_model.predict(X_test_transformed)

# Evaluate the model
lasso_mae = mean_absolute_error(y_test, lasso_pred)
lasso_mse = mean_squared_error(y_test, lasso_pred)
lasso_rmse = lasso_mse ** 0.5
lasso_r2 = r2_score(y_test, lasso_pred)

# Display results
print("\nLASSO REGRESSION RESULTS")

print("MAE:", lasso_mae)
print("MSE:", lasso_mse)
print("RMSE:", lasso_rmse)
print("R2 Score:", lasso_r2)





# ==========================================
# ELASTICNET REGRESSION
# ==========================================



# Create ElasticNet model
elastic_model = ElasticNet(
    alpha=0.01,
    l1_ratio=0.5,
    max_iter=10000
)

# Train the model
elastic_model.fit(X_train_transformed, y_train)

# Make predictions
elastic_pred = elastic_model.predict(X_test_transformed)

# Evaluate the model
elastic_mae = mean_absolute_error(y_test, elastic_pred)
elastic_mse = mean_squared_error(y_test, elastic_pred)
elastic_rmse = elastic_mse ** 0.5
elastic_r2 = r2_score(y_test, elastic_pred)

# Display results
print("\nELASTICNET REGRESSION RESULTS")

print("MAE:", elastic_mae)
print("MSE:", elastic_mse)
print("RMSE:", elastic_rmse)
print("R2 Score:", elastic_r2)




# KNN Regression
knn_model = KNeighborsRegressor(n_neighbors=5)

knn_model.fit(X_train_transformed, y_train)

knn_pred = knn_model.predict(X_test_transformed)

knn_mae = mean_absolute_error(y_test, knn_pred)
knn_mse = mean_squared_error(y_test, knn_pred)
knn_rmse = knn_mse ** 0.5
knn_r2 = r2_score(y_test, knn_pred)

print("\nKNN REGRESSION RESULTS")
print("MAE:", knn_mae)
print("MSE:", knn_mse)
print("RMSE:", knn_rmse)
print("R2 Score:", knn_r2)




                # Decision Tree Regression
tree_model = DecisionTreeRegressor(random_state=42)

tree_model.fit(X_train_transformed, y_train)

tree_pred = tree_model.predict(X_test_transformed)

tree_mae = mean_absolute_error(y_test, tree_pred)
tree_mse = mean_squared_error(y_test, tree_pred)
tree_rmse = tree_mse ** 0.5
tree_r2 = r2_score(y_test, tree_pred)

print("\nDECISION TREE REGRESSION RESULTS")
print("MAE:", tree_mae)
print("MSE:", tree_mse)
print("RMSE:", tree_rmse)
print("R2 Score:", tree_r2)





# Random Forest Regression
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_transformed, y_train)

rf_pred = rf_model.predict(X_test_transformed)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = rf_mse ** 0.5
rf_r2 = r2_score(y_test, rf_pred)

print("\nRANDOM FOREST REGRESSION RESULTS")
print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)



# ==========================================
# XGBOOST REGRESSION
# ==========================================

xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

xgb_model.fit(X_train_transformed, y_train)
xgb_pred = xgb_model.predict(X_test_transformed)

xgb_mae = mean_absolute_error(y_test, xgb_pred)
xgb_mse = mean_squared_error(y_test, xgb_pred)
xgb_rmse = xgb_mse ** 0.5
xgb_r2 = r2_score(y_test, xgb_pred)

print("\nXGBOOST REGRESSION RESULTS")
print("MAE:", xgb_mae)
print("MSE:", xgb_mse)
print("RMSE:", xgb_rmse)
print("R2 Score:", xgb_r2)


# ==========================================
# CATBOOST REGRESSION
# ==========================================

cat_model = CatBoostRegressor(
    iterations=100,
    learning_rate=0.05,
    depth=3,
    random_seed=42,
    verbose=0
)

cat_model.fit(X_train_transformed, y_train)
cat_pred = cat_model.predict(X_test_transformed)

cat_mae = mean_absolute_error(y_test, cat_pred)
cat_mse = mean_squared_error(y_test, cat_pred)
cat_rmse = cat_mse ** 0.5
cat_r2 = r2_score(y_test, cat_pred)

print("\nCATBOOST REGRESSION RESULTS")
print("MAE:", cat_mae)
print("MSE:", cat_mse)
print("RMSE:", cat_rmse)
print("R2 Score:", cat_r2)


# ==========================================
# ADABOOST REGRESSION
# ==========================================

ada_model = AdaBoostRegressor(
    n_estimators=100,
    learning_rate=0.05,
    random_state=42
)

ada_model.fit(X_train_transformed, y_train)
ada_pred = ada_model.predict(X_test_transformed)

ada_mae = mean_absolute_error(y_test, ada_pred)
ada_mse = mean_squared_error(y_test, ada_pred)
ada_rmse = ada_mse ** 0.5
ada_r2 = r2_score(y_test, ada_pred)

print("\nADABOOST REGRESSION RESULTS")
print("MAE:", ada_mae)
print("MSE:", ada_mse)
print("RMSE:", ada_rmse)
print("R2 Score:", ada_r2)


# ==========================================
# GRADIENT BOOSTING REGRESSION
# ==========================================

gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb_model.fit(X_train_transformed, y_train)
gb_pred = gb_model.predict(X_test_transformed)

gb_mae = mean_absolute_error(y_test, gb_pred)
gb_mse = mean_squared_error(y_test, gb_pred)
gb_rmse = gb_mse ** 0.5
gb_r2 = r2_score(y_test, gb_pred)

print("\nGRADIENT BOOSTING REGRESSION RESULTS")
print("MAE:", gb_mae)
print("MSE:", gb_mse)
print("RMSE:", gb_rmse)
print("R2 Score:", gb_r2)


# ==========================================
# SUPPORT VECTOR REGRESSION (SVR)
# ==========================================

svr_model = SVR(
    kernel="rbf",
    C=1.0,
    epsilon=0.1
)

svr_model.fit(X_train_transformed, y_train)
svr_pred = svr_model.predict(X_test_transformed)

svr_mae = mean_absolute_error(y_test, svr_pred)
svr_mse = mean_squared_error(y_test, svr_pred)
svr_rmse = svr_mse ** 0.5
svr_r2 = r2_score(y_test, svr_pred)

print("\nSUPPORT VECTOR REGRESSION RESULTS")
print("MAE:", svr_mae)
print("MSE:", svr_mse)
print("RMSE:", svr_rmse)
print("R2 Score:", svr_r2)


# ==========================================
# FEATURE IMPORTANCE ANALYSIS
# ==========================================



# Get feature importance from CatBoost
feature_importance = cat_model.get_feature_importance()

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
})

# Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display feature importance
print("\nCATBOOST FEATURE IMPORTANCE")
print(importance_df)

# Save results
(PROJECT_ROOT / "results").mkdir(parents=True, exist_ok=True)
importance_df.to_csv(
    PROJECT_ROOT / "results" / "catboost_feature_importance.csv",
    index=False
)

# Plot top 10 features
top_features = importance_df.head(10)

plt.figure(figsize=(10, 6))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 10 Features for GlyHb Prediction")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(PROJECT_ROOT / "results" / "catboost_feature_importance.png")
plt.show()

print("\nFeature importance analysis completed!")





if __name__ == "__main__":
    # Save the best regression model
    (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        models["CatBoost"],
        PROJECT_ROOT / "models" / "best_regression_model.pkl"
    )

    # Save regression preprocessor
    joblib.dump(
        preprocessor,
        PROJECT_ROOT / "models" / "regression_preprocessor.pkl"
    )

print("Regression model saved successfully!")


def get_regression_models(random_state: int = 42) -> dict:
    """Return a dictionary of regression models to train."""
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=random_state),
        "Lasso": Lasso(random_state=random_state),
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(random_state=random_state),
        "ExtraTrees": ExtraTreesRegressor(random_state=random_state),
        "AdaBoost": AdaBoostRegressor(random_state=random_state),
        "GradientBoosting": GradientBoostingRegressor(random_state=random_state),
        "SVR": SVR(),
    }


def train_regression_models(X_train_data, y_train_data, preprocessor_obj, models: dict = None) -> dict:
    """Fit a Pipeline(preprocessor, model) for each regression model."""
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    if models is None:
        models = get_regression_models()
    trained = {}
    for name, reg in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor_obj)),
                ("model", clone(reg)),
            ]
        )
        pipe.fit(X_train_data, y_train_data)
        trained[name] = pipe
    return trained


def evaluate_regression_model(model, X_test_data, y_test_data) -> dict:
    """Evaluate a fitted regression model and return MAE, MSE, RMSE, and R2."""
    preds = model.predict(X_test_data)
    mse = float(mean_squared_error(y_test_data, preds))
    return {
        "MAE": float(mean_absolute_error(y_test_data, preds)),
        "MSE": mse,
        "RMSE": float(mse ** 0.5),
        "R2": float(r2_score(y_test_data, preds)),
    }

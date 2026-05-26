import os
import pandas as pd
import pickle
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Fetch and save data locally
raw_data = fetch_california_housing()
df = pd.DataFrame(raw_data.data, columns=raw_data.feature_names)
df["Price"] = raw_data.target
df.to_csv("data/california_housing.csv", index=False)

# Separate features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Define Hyperparameter Tuning Grid
param_grid = {
    "criterion": ["squared_error", "friedman_mse"],
    "max_depth": [4, 6, 8, 10, 12, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8]
}

# 4. Grid Search Optimization
print("Starting Decision Tree Regression Hyperparameter Tuning...")
grid_search = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_
print("\nOptimal Parameters Selected:")
print(grid_search.best_params_)

# 5. Export artifacts
pickle.dump(best_model, open("models/dt_reg_model.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("\nTuned Decision Tree Regression Model Saved Successfully")
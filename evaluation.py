import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load artifacts
model = pickle.load(open("models/dt_reg_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# Load dataset
df = pd.read_csv("data/california_housing.csv")
X = df.drop("Price", axis=1)
y = df["Price"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_test_scaled = scaler.transform(X_test)
pred = model.predict(X_test_scaled)

print("Model Hyperparameters:")
print(f"Criterion: {model.criterion}")
print(f"Max Depth: {model.max_depth}")
print(f"Min Samples Split: {model.min_samples_split}")
print(f"Min Samples Leaf: {model.min_samples_leaf}")

print("\nRegression Metrics:")
print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
print("R2 Score (Variance Explained):", r2_score(y_test, pred))

# Plot Actual vs Predicted
plt.scatter(y_test, pred, alpha=0.3, color="teal")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Price ($100k)")
plt.ylabel("Predicted Price ($100k)")
plt.title("Actual vs Predicted House Values")
plt.show()
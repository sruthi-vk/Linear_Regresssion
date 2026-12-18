import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the dataset
df = pd.read_csv("odb.csv")

# 2. Clean the column names
df.columns = df.columns.str.strip()

# Convert fours and sixes into numbers
df["4s"] = pd.to_numeric(
    df["4s"].astype(str).str.replace("+", "", regex=False),
    errors="coerce"
)

df["6s"] = pd.to_numeric(
    df["6s"].astype(str).str.replace("+", "", regex=False),
    errors="coerce"
)

# 3. Select input features (X)
X = df[
    ["Mat", "Inns", "NO", "BF", "100", "50", "0", "4s", "6s"]
]

# 4. Select output (Y)
y = df["Runs"]

# 5. Handle missing values
data = pd.concat([X, y], axis=1).dropna()

X = data.drop("Runs", axis=1)
y = data["Runs"]

# 6. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Create the Linear Regression model
model = LinearRegression()

# 8. Train the model
model.fit(X_train, y_train)

# 9. Predict the test data
y_pred = model.predict(X_test)

# 10. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("LINEAR REGRESSION RESULTS")
print("-------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# 11. Compare actual and predicted runs
results = pd.DataFrame({
    "Actual Runs": y_test.values,
    "Predicted Runs": y_pred.round(2)
})

print("\nACTUAL VS PREDICTED RUNS")
print(results.head(10))

# 12. Plot the graph
plt.scatter(y_test, y_pred)

plt.xlabel("Actual Runs")
plt.ylabel("Predicted Runs")
plt.title("Linear Regression - Actual vs Predicted Runs")

# Reference line
minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot([minimum, maximum], [minimum, maximum], "r--")

plt.show()

# 13. Predict runs for a new player
new_player = pd.DataFrame([{
    "Mat": 100,
    "Inns": 95,
    "NO": 10,
    "BF": 3000,
    "100": 5,
    "50": 20,
    "0": 5,
    "4s": 250,
    "6s": 50
}])

predicted_runs = model.predict(new_player)

print("\nPredicted Runs for New Player:",
      round(predicted_runs[0], 2))

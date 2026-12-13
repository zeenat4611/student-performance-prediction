import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
data = pd.read_csv('math_score_predictions.csv')

# Basic data overview
print(data.head())
print(data.info())
print(data.describe())

# Encode categorical variables
data_encoded = pd.get_dummies(data, drop_first=True)

# Features and target
X = data_encoded.drop('Actual Math Score', axis=1)
y = data_encoded['Predicted Math Score']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Plot Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Math Scores")
plt.ylabel("Predicted Math Scores")
plt.title("Actual vs Predicted Math Scores")
plt.show()

# Add predictions to DataFrame
results_df = pd.DataFrame({
    'Actual Math Score': y_test.values,
    'Predicted Math Score': y_pred
})

# Display first 10 rows of actual vs predicted
print("\nActual vs Predicted Math Scores:")
print(results_df.head(10))

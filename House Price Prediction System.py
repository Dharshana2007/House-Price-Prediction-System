import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib

# Load dataset

df = pd.read_csv("house.csv")

print("Dataset loaded successfully!")

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nMissing values:")
print(df.isnull().sum())

# DATA CLEANING

print("\n--- DATA CLEANING ---")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows containing missing values
df = df.dropna()

print("\nDataset after cleaning:")
print(df.shape)

print("\nCleaned dataset:")
print(df.head())

# DATA EXPLORATION

print("\n--- DATA EXPLORATION ---")

# Statistical information
print("\nStatistical Summary:")
print(df.describe())

# Dataset information
print("\nDataset Information:")
print(df.info())

# DATA VISUALIZATION

import matplotlib.pyplot as plt

# Display house price distribution
plt.figure(figsize=(8, 5))

plt.hist(df["medv"], bins=20)

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")

plt.show()

# SELECT INPUT AND OUTPUT FEATURES

print("\n--- MODEL TRAINING ---")

X = df.drop("medv", axis=1)

y = df["medv"]

print("Input features:")
print(X.head())

print("\nTarget values:")
print(y.head())

# SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# CREATE AND TRAIN MODEL

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# PREDICT HOUSE PRICES

y_pred = model.predict(X_test)

print("\nActual House Prices:")
print(y_test.head())

print("\nPredicted House Prices:")
print(y_pred[:5])

# MODEL EVALUATION

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n--- MODEL PERFORMANCE ---")

print("Mean Absolute Error:", mae)

print("Mean Squared Error:", mse)

print("Root Mean Squared Error:", rmse)

print("R2 Score:", r2)

# SAVE TRAINED MODEL

joblib.dump(model, "house_price_model.pkl")

print("\nModel saved successfully!")





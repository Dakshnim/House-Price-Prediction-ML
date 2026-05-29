"""
House Price Prediction - Model Training Script

Trains a Linear Regression model on train.csv and saves it for the Flask app.
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Base directory (same folder as this script)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "train.csv"
MODEL_PATH = BASE_DIR / "house_price_model.pkl"

# ---------------------------------------------------------------------------
# Step 1: Load the dataset from train.csv
# ---------------------------------------------------------------------------
data = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------------------
# Step 2: Select features and target column
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = ["GrLivArea", "BedroomAbvGr", "FullBath"]
TARGET_COLUMN = "SalePrice"

X = data[FEATURE_COLUMNS]
y = data[TARGET_COLUMN]

# ---------------------------------------------------------------------------
# Step 3: Split into training and testing sets (80/20)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------------------------
# Step 4: Train Linear Regression model
# ---------------------------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# Step 5: Evaluate on test set
# ---------------------------------------------------------------------------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R2 Score: {r2:.4f}")

# ---------------------------------------------------------------------------
# Step 6: Save model as house_price_model.pkl
# ---------------------------------------------------------------------------
with open(MODEL_PATH, "wb") as model_file:
    pickle.dump(model, model_file)

print(f"Model saved to {MODEL_PATH}")

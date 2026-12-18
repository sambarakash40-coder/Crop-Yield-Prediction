"""
Crop Yield Prediction Using Historical Agricultural Data
Random Forest Regression implementation based on the project report.

Required CSV: agricultural_data.csv
Required columns:
Crop, Area (ha), Rainfall (mm), Temperature (°C), Fertilizer (kg), Yield
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_FILE = "agricultural_data.csv"

FEATURES = [
    "Crop",
    "Area (ha)",
    "Rainfall (mm)",
    "Temperature (°C)",
    "Fertilizer (kg)",
]
TARGET = "Yield"


def main():
    # Load the dataset. The report specifies latin1 encoding.
    try:
        df = pd.read_csv(DATA_FILE, encoding="latin1")
    except FileNotFoundError:
        print(f"Error: {DATA_FILE} was not found.")
        print("Place agricultural_data.csv in the same folder as app.py.")
        return

    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        print("The dataset is missing these required columns:")
        for column in missing_columns:
            print(f"- {column}")
        print("\nPlease check the CSV column names.")
        return

    df = df.dropna(subset=required_columns)

    if len(df) < 5:
        print("Error: At least 5 complete records are required to train and test the model.")
        return

    print("First five records:")
    print(df.head())
    print("\nDataset columns:")
    print(list(df.columns))

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("crop_encoder", OneHotEncoder(handle_unknown="ignore"), ["Crop"])
        ],
        remainder="passthrough",
    )

    # The implementation algorithm in the report specifies 200 decision trees.
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(n_estimators=200, random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

    results = pd.DataFrame(
        {"Actual Yield": y_test.values, "Predicted Yield": y_pred}
    )
    print("\nActual vs Predicted Yield:")
    print(results.to_string(index=False))

    # Example prediction values shown in the project report.
    new_data = pd.DataFrame(
        [
            {
                "Crop": "Rice",
                "Area (ha)": 125,
                "Rainfall (mm)": 1300,
                "Temperature (°C)": 28,
                "Fertilizer (kg)": 175,
            }
        ]
    )

    predicted_yield = model.predict(new_data)[0]
    print("\nExample Crop Yield Prediction:")
    print(f"Predicted Yield: {predicted_yield:.2f}")


if __name__ == "__main__":
    main()
  

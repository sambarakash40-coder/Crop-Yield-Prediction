import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾", layout="centered")

DATA_CANDIDATES = ["agricultural_data.csv", "agricultural_data (1).csv"]
FEATURES = ["Crop", "Area (ha)", "Rainfall (mm)", "Temperature (°C)", "Fertilizer (kg)"]
TARGET = "Yield"

@st.cache_data
def load_data(path):
    return pd.read_csv(path, encoding="latin1")

@st.cache_resource
def train_model(data):
    X = data[FEATURES].copy()
    y = pd.to_numeric(data[TARGET], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    numeric_features = FEATURES[1:]
    preprocessor = ColumnTransformer([
        ("crop", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["Crop"]),
        ("numeric", SimpleImputer(strategy="median"), numeric_features),
    ])
    model = Pipeline([("preprocessor", preprocessor),
                      ("regressor", RandomForestRegressor(n_estimators=200, random_state=42))])
    model.fit(X, y)
    return model, X, y

st.title("🌾 Crop Yield Prediction")
st.caption("Estimate crop yield using the historical dataset and a Random Forest model.")
st.info("Academic demonstration only. Predictions are estimates from the supplied sample dataset, not guaranteed farm outcomes.")

csv_path = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
if csv_path is None:
    st.error("Dataset not found. Upload agricultural_data.csv (or agricultural_data (1).csv) to the same GitHub repository as app.py.")
    st.stop()

try:
    df = load_data(csv_path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        st.error("The dataset is missing required columns: " + ", ".join(missing))
        st.write("Columns found:", list(df.columns))
        st.stop()
    df = df.dropna(subset=["Crop", TARGET])
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    if len(df) < 5:
        st.error("At least five valid dataset rows are needed to train this model.")
        st.stop()
    model, X_train_all, y_train_all = train_model(df)
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")
    st.stop()

col1, col2 = st.columns(2)
col1.metric("Dataset records", f"{len(df):,}")
col2.metric("Crop types", f"{df['Crop'].nunique():,}")
st.divider()
st.subheader("Enter farm details")
with st.form("prediction_form"):
    crops = sorted(df["Crop"].astype(str).unique().tolist())
    crop = st.selectbox("Crop", crops)
    c1, c2 = st.columns(2)
    area = c1.number_input("Land area (hectares)", min_value=0.01, value=1.0, step=0.5)
    rainfall = c2.number_input("Rainfall (mm)", min_value=0.0, value=float(pd.to_numeric(df["Rainfall (mm)"], errors="coerce").median()), step=10.0)
    c3, c4 = st.columns(2)
    temperature = c3.number_input("Temperature (°C)", value=float(pd.to_numeric(df["Temperature (°C)"], errors="coerce").median()), step=1.0)
    fertilizer = c4.number_input("Fertilizer (kg)", min_value=0.0, value=float(pd.to_numeric(df["Fertilizer (kg)"], errors="coerce").median()), step=5.0)
    submitted = st.form_submit_button("🔍 Predict crop yield", use_container_width=True)

if submitted:
    sample = pd.DataFrame([{"Crop": crop, "Area (ha)": area, "Rainfall (mm)": rainfall,
                            "Temperature (°C)": temperature, "Fertilizer (kg)": fertilizer}])
    try:
        prediction = float(model.predict(sample)[0])
        st.success("Prediction completed")
        st.metric("Estimated crop yield", f"{prediction:,.2f} (dataset yield units)")
        st.caption("The output unit follows the Yield column in your dataset. Confirm that unit in your project documentation before real farm use.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("View dataset preview"):
    st.dataframe(df.head(20), use_container_width=True)

st.caption("Model: Random Forest Regression · Features: crop, area, rainfall, temperature and fertilizer")

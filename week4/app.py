import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(HERE, "house_price_model.joblib"))
data = pd.read_csv(os.path.join(HERE, "Hyderabad_House_Data.csv"))

st.title("Hyderabad House Rent Predictor")

values = {}
for col in model.feature_names_in_:
    if col in ["log_area", "area_per_bedroom"]:
        continue
    s = data[col].dropna()
    if not pd.api.types.is_numeric_dtype(s):
        values[col] = st.selectbox(col, sorted(s.astype(str).unique()))
    elif s.nunique() <= 10:
        values[col] = st.selectbox(col, sorted(s.unique()))
    else:
        values[col] = st.number_input(col, min_value=float(s.min()),
                                      max_value=float(s.max()),
                                      value=float(s.median()))

if st.button("Predict rent"):
    row = pd.DataFrame([values])
    row["log_area"] = np.log1p(row["Area"])
    row["area_per_bedroom"] = row["Area"] / row["Bedrooms"].replace(0, np.nan)
    price = model.predict(row[list(model.feature_names_in_)])[0]
    st.success(f"Predicted rent: Rs {price:,.0f}")

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(HERE, "house_price_model.joblib"))

# Dropdown choices come from the values the model saw during training
encoder = model.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
furnishing_seen, tenants_seen, locality_seen = encoder.categories_

st.title("Hyderabad House Rent Predictor")

area = st.number_input("Area (sqft)", min_value=100, max_value=10000, value=1400)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
furnishing = st.selectbox("Furnishing", ["Furnished", "Semi-Furnished", "Unfurnished"])
tenants = st.selectbox("Tenants", ["Bachelors/Family", "Bachelors", "Family"])
locality = st.selectbox("Locality", [x for x in locality_seen if x],
                        format_func=str.title)

if st.button("Predict rent"):
    row = pd.DataFrame([{
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Furnishing": furnishing,
        "Tennants": tenants,
        "Area": area,
        "Locality": locality,
        "log_area": np.log1p(area),
        "area_per_bedroom": area / bedrooms,
    }])
    rent = model.predict(row[list(model.feature_names_in_)])[0]
    st.success(f"Predicted rent: Rs {rent:,.0f} per month")

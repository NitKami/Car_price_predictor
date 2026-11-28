"""Streamlit app: estimate a used car's resale price.

    streamlit run car_price_app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import DATA_YEAR, OWNER_ORDER, load_data, prepare


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_reference():
    return load_data("Cardetails.csv")


model, ref = load_model(), load_reference()
metrics = json.loads(Path("reports/metrics.json").read_text())
best = metrics["models"][metrics["best_model"]]

st.title("Used Car Price Estimator")
st.caption(
    f"{metrics['best_model']} trained on {metrics['rows']:,} Indian used-car listings. "
    f"On held-out cars it explains {best['r2']:.0%} of price variation, with a typical error of about {best['mape_pct']:.0f}%."
)

col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Brand", sorted(ref["brand"].unique()), index=sorted(ref["brand"].unique()).index("Maruti"))
    year = st.slider("Year of manufacture", int(ref["year"].min()), DATA_YEAR, 2015)
    km_driven = st.number_input("Kilometres driven", min_value=1000, max_value=500000, value=50000, step=5000)
    fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG", "LPG"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
with col2:
    owner = st.selectbox("Owner", OWNER_ORDER[1:] + OWNER_ORDER[:1])
    seller_type = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
    mileage = st.number_input("Mileage (kmpl)", min_value=5.0, max_value=40.0, value=19.0, step=0.5)
    engine = st.number_input("Engine (CC)", min_value=600, max_value=5000, value=1200, step=50)
    max_power = st.number_input("Max power (bhp)", min_value=30.0, max_value=400.0, value=80.0, step=5.0)
    seats = st.selectbox("Seats", [5, 4, 6, 7, 8, 9, 10], index=0)

if st.button("Estimate price", type="primary"):
    raw = pd.DataFrame([{
        "name": brand, "year": year, "km_driven": km_driven, "fuel": fuel, "seller_type": seller_type,
        "transmission": transmission, "owner": owner, "mileage": mileage, "engine": engine,
        "max_power": max_power, "seats": seats,
    }])
    price = float(model.predict(prepare(raw))[0])
    low, high = price * (1 - best["mape_pct"] / 100), price * (1 + best["mape_pct"] / 100)
    st.metric("Estimated price", f"₹{price / 1e5:.2f} lakh")
    st.write(f"Likely range: ₹{low / 1e5:.2f} – {high / 1e5:.2f} lakh (± the model's typical error).")
    if brand in ref["brand"].value_counts()[lambda s: s < 10].index:
        st.warning(f"Only a few {brand} cars are in the data, so this estimate is less reliable.")

st.caption(f"Prices are from listings up to {DATA_YEAR}; they are not adjusted to today's market.")

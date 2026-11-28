from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from features import load_data, prepare, _number

ROOT = Path(__file__).resolve().parents[1]


def test_number_parsing():
    assert _number("23.4 kmpl") == 23.4
    assert _number("1248 CC") == 1248.0
    assert np.isnan(_number(" bhp"))


def test_cleaning_drops_missing_and_duplicates():
    df = load_data(ROOT / "Cardetails.csv")
    assert not df.duplicated().any()
    assert df[["mileage", "engine", "max_power"]].notna().all().all()
    assert (df["age"] >= 0).all()


@pytest.mark.skipif(not (ROOT / "model.pkl").exists(), reason="run train.py first")
def test_model_never_predicts_negative_and_handles_unknown_brand():
    model = joblib.load(ROOT / "model.pkl")
    cars = prepare(pd.DataFrame([
        {"name": "Maruti Swift", "year": 2015, "km_driven": 60000, "fuel": "Petrol", "seller_type": "Individual",
         "transmission": "Manual", "owner": "First Owner", "mileage": "20 kmpl", "engine": "1197 CC",
         "max_power": "82 bhp", "seats": 5},
        # very old, very high km: the old linear model went negative on cars like this
        {"name": "Tata Indica", "year": 1995, "km_driven": 400000, "fuel": "Diesel", "seller_type": "Individual",
         "transmission": "Manual", "owner": "Fourth & Above Owner", "mileage": "15 kmpl", "engine": "1400 CC",
         "max_power": "53 bhp", "seats": 5},
        # brand the model has never seen
        {"name": "Tesla Model 3", "year": 2019, "km_driven": 20000, "fuel": "Petrol", "seller_type": "Dealer",
         "transmission": "Automatic", "owner": "First Owner", "mileage": "20 kmpl", "engine": "1500 CC",
         "max_power": "150 bhp", "seats": 5},
    ]))
    preds = model.predict(cars)
    assert (preds > 0).all()
    assert preds[0] > preds[1]  # newer, low-km car is worth more

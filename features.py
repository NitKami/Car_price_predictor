"""Cleaning shared by training and the app, so both see the data the same way."""
import numpy as np
import pandas as pd

DATA_YEAR = 2020  # newest car in Cardetails.csv; age is measured from here

NUMERIC = ["age", "km_driven", "mileage", "engine", "max_power", "seats"]
CATEGORICAL = ["brand", "fuel", "seller_type", "transmission"]
ORDINAL = ["owner"]
OWNER_ORDER = ["Test Drive Car", "First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]


def _number(value) -> float:
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248.0, ' bhp' or missing -> NaN."""
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return np.nan


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["brand"] = out["name"].str.split().str[0]
    for col in ["mileage", "engine", "max_power"]:
        out[col] = out[col].apply(_number)
    out["age"] = DATA_YEAR - out["year"]
    return out


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).drop(columns=["torque"])
    df = prepare(df)
    # drop rows with missing specs and exact duplicate listings (duplicates would leak into the test set)
    df = df.dropna(subset=NUMERIC).drop_duplicates()
    return df.reset_index(drop=True)

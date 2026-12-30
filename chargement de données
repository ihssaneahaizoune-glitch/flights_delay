import pandas as pd
df0 = pd.read_csv(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample\flights_sample_3m.csv", nrows=1000)
print(df0.dtypes)
print(df0.head())
dtypes = {
    "AIRLINE_CODE": "category", "ORIGIN": "category", "DEST": "category",
    "CANCELLED": "int8", "DIVERTED": "int8",
    "DISTANCE": "float32", "DEP_DELAY": "float32", "ARR_DELAY": "float32",
    "DELAY_DUE_CARRIER": "float32", "DELAY_DUE_WEATHER": "float32",
    "DELAY_DUE_NAS": "float32", "DELAY_DUE_SECURITY": "float32",
    "DELAY_DUE_LATE_AIRCRAFT": "float32",
}
df = pd.read_csv(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample\flights_sample_3m.csv", dtype=dtypes, parse_dates=["FL_DATE"])
df.info(memory_usage="deep")
from pathlib import Path

dossier = Path(r"C:\Users\ihssa\OneDrive\Desktop\AI\flights_sample")

df.to_parquet(dossier / "flights_base.parquet", index=False)

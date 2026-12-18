"""End-to-end: raw retail data -> features -> model, in one scikit-learn pipeline.

Run: python examples/quickstart.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline

import feature_forge as ff

rng = np.random.default_rng(42)
dates = pd.date_range("2025-01-01", "2026-06-30", freq="D")
stores = [f"S{i}" for i in range(8)]
df = pd.DataFrame([(s, d) for s in stores for d in dates], columns=["store", "date"])
df["promo"] = rng.random(len(df)) < 0.1
df["price"] = rng.uniform(8, 12, len(df))
df["units"] = (50 + 10 * np.sin(2 * np.pi * df.date.dt.day_of_year / 365) + 15 * df.promo
               + 5 * (df.date.dt.day_of_week >= 5) + df.store.str[1:].astype(int) * 3 + rng.normal(0, 4, len(df)))

print(ff.quick_profile(df), "\n")

features = make_pipeline(
    ff.LagRollingFeatures("units", "date", group_cols=["store"], lags=[1, 7, 14], windows=[7, 28]),
    ff.DateTimeFeatures(["date"]),
    ff.FrequencyEncoder(["store"]),
    ff.DropConstant(),
)
X = features.fit_transform(df).drop(columns=["units", "store"])
y = df["units"]
cut = X.index[df.date >= "2026-04-01"]
train, test = X.index.difference(cut), cut

model = HistGradientBoostingRegressor(random_state=0).fit(X.loc[train].astype(float), y.loc[train])
pred = model.predict(X.loc[test].astype(float))
wape = np.abs(y.loc[test] - pred).sum() / y.loc[test].abs().sum()
naive = X.loc[test, "units_lag7"]
naive_wape = np.abs(y.loc[test] - naive).sum() / y.loc[test].abs().sum()
print(f"{X.shape[1]} features built. Test WAPE {wape:.3f} vs seasonal-naive {naive_wape:.3f}")

import numpy as np
import pandas as pd
from ._base import FrameTransformer


class DateTimeFeatures(FrameTransformer):
    """Calendar parts plus cyclical (sin/cos) encodings, so December sits next to January.

    Parameters
    ----------
    columns : list of datetime-like columns to expand.
    parts : calendar parts to extract.
    cyclical : add sin/cos for month, day_of_week and hour.
    drop_original : drop the source columns.
    """

    PERIODS = {"month": 12, "day_of_week": 7, "hour": 24}

    def __init__(self, columns, parts=("year", "month", "day", "day_of_week", "weekofyear", "quarter", "is_weekend"),
                 cyclical=True, drop_original=True):
        self.columns, self.parts, self.cyclical, self.drop_original = columns, parts, cyclical, drop_original

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for c in self.columns:
            d = pd.to_datetime(out[c])
            for p in self.parts:
                if p == "weekofyear":
                    out[f"{c}_weekofyear"] = d.dt.isocalendar().week.astype("int64")
                elif p == "is_weekend":
                    out[f"{c}_is_weekend"] = (d.dt.day_of_week >= 5).astype("int64")
                else:
                    out[f"{c}_{p}"] = getattr(d.dt, p)
            if self.cyclical:
                for p, period in self.PERIODS.items():
                    v = getattr(d.dt, p)
                    if p == "hour" and (v == 0).all():
                        continue
                    out[f"{c}_{p}_sin"] = np.sin(2 * np.pi * v / period)
                    out[f"{c}_{p}_cos"] = np.cos(2 * np.pi * v / period)
            if self.drop_original:
                out = out.drop(columns=c)
        self.feature_names_out_ = list(out.columns)
        return out

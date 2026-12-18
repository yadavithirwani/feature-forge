import pandas as pd
from ._base import FrameTransformer


class LagRollingFeatures(FrameTransformer):
    """Leak-free lags and rolling statistics per group (e.g. per store, per SKU).

    Rolling windows are computed on the target **shifted by `min_lag`**, so a row never sees its own
    (or future) value. Rows must be sortable by `time_col`.
    """

    def __init__(self, target, time_col, group_cols=(), lags=(1, 7), windows=(7, 28), stats=("mean", "std"), min_lag=1):
        self.target, self.time_col, self.group_cols = target, time_col, group_cols
        self.lags, self.windows, self.stats, self.min_lag = lags, windows, stats, min_lag

    def transform(self, X):
        self._check(X)
        out = X.sort_values([*self.group_cols, self.time_col]).copy()
        g = out.groupby(list(self.group_cols), sort=False)[self.target] if self.group_cols else out[self.target]
        for lag in self.lags:
            out[f"{self.target}_lag{lag}"] = g.shift(lag)
        shifted = g.shift(self.min_lag)
        groups = [out[c] for c in self.group_cols]
        for w in self.windows:
            roll = shifted.groupby(groups, sort=False).rolling(w, min_periods=1) if self.group_cols \
                else shifted.rolling(w, min_periods=1)
            for s in self.stats:
                vals = getattr(roll, s)()
                if self.group_cols:
                    vals = vals.reset_index(level=list(range(len(self.group_cols))), drop=True)
                out[f"{self.target}_roll{w}_{s}"] = vals
        out = out.loc[X.index]  # restore caller's row order
        self.feature_names_out_ = list(out.columns)
        return out

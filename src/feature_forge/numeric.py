import numpy as np
from ._base import FrameTransformer


class RatioFeatures(FrameTransformer):
    """Add ratios like revenue/visits. Division by zero gives NaN, never inf."""

    def __init__(self, pairs):
        self.pairs = pairs  # list of (numerator, denominator)

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for num, den in self.pairs:
            d = out[den].replace(0, np.nan)
            out[f"{num}_per_{den}"] = out[num] / d
        self.feature_names_out_ = list(out.columns)
        return out


class SafeLog(FrameTransformer):
    """log1p for skewed, non-negative columns. Negative values are clipped at 0 first."""

    def __init__(self, columns, suffix="_log"):
        self.columns, self.suffix = columns, suffix

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for c in self.columns:
            out[c + self.suffix] = np.log1p(out[c].clip(lower=0))
        self.feature_names_out_ = list(out.columns)
        return out

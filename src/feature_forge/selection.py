import numpy as np
from ._base import FrameTransformer


class DropConstant(FrameTransformer):
    """Drop columns whose most common value covers at least `threshold` of training rows."""

    def __init__(self, threshold=1.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        super().fit(X)
        self.drop_ = [c for c in X.columns if X[c].value_counts(normalize=True, dropna=False).iloc[0] >= self.threshold]
        return self

    def transform(self, X):
        self._check(X)
        out = X.drop(columns=self.drop_, errors="ignore")
        self.feature_names_out_ = list(out.columns)
        return out


class DropCorrelated(FrameTransformer):
    """Drop one of each pair of numeric columns with |correlation| above `threshold` (keeps the first)."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        super().fit(X)
        corr = X.select_dtypes("number").corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        self.drop_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        return self

    def transform(self, X):
        self._check(X)
        out = X.drop(columns=self.drop_, errors="ignore")
        self.feature_names_out_ = list(out.columns)
        return out

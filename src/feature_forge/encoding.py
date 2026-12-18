import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from ._base import FrameTransformer


class RareCategoryGrouper(FrameTransformer):
    """Replace categories seen in less than `min_frac` of training rows (and unseen ones) with `other`."""

    def __init__(self, columns, min_frac=0.01, other="__rare__"):
        self.columns, self.min_frac, self.other = columns, min_frac, other

    def fit(self, X, y=None):
        super().fit(X)
        self.keep_ = {c: set(X[c].value_counts(normalize=True).loc[lambda s: s >= self.min_frac].index) for c in self.columns}
        return self

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for c in self.columns:
            out[c] = out[c].where(out[c].isin(self.keep_[c]), self.other)
        self.feature_names_out_ = list(out.columns)
        return out


class FrequencyEncoder(FrameTransformer):
    """Encode each category by how often it appears in training data. Unseen categories get 0."""

    def __init__(self, columns, normalize=True, suffix="_freq"):
        self.columns, self.normalize, self.suffix = columns, normalize, suffix

    def fit(self, X, y=None):
        super().fit(X)
        self.maps_ = {c: X[c].value_counts(normalize=self.normalize).to_dict() for c in self.columns}
        return self

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for c in self.columns:
            out[c + self.suffix] = out[c].map(self.maps_[c]).fillna(0.0).astype(float)
        self.feature_names_out_ = list(out.columns)
        return out


class OutOfFoldTargetEncoder(FrameTransformer):
    """Smoothed target (mean) encoding that does not leak the target.

    `fit_transform` on training data uses **out-of-fold** means, so a row's encoding never uses its own
    target. `transform` on new data uses means from all training data. Smoothing pulls rare categories
    toward the global mean: enc = (n * mean + m * prior) / (n + m).
    """

    def __init__(self, columns, smoothing=20.0, n_splits=5, random_state=0, suffix="_te"):
        self.columns, self.smoothing, self.n_splits, self.random_state, self.suffix = columns, smoothing, n_splits, random_state, suffix

    def _stats(self, col, y):
        df = pd.DataFrame({"c": col.values, "y": np.asarray(y, dtype=float)})
        agg = df.groupby("c")["y"].agg(["sum", "count"])
        prior = df["y"].mean()
        return ((agg["sum"] + self.smoothing * prior) / (agg["count"] + self.smoothing)).to_dict(), prior

    def fit(self, X, y):
        super().fit(X)
        self.maps_, self.prior_ = {}, float(np.mean(y))
        for c in self.columns:
            self.maps_[c], _ = self._stats(X[c], y)
        return self

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for c in self.columns:
            out[c + self.suffix] = out[c].map(self.maps_[c]).astype(float).fillna(self.prior_)
        self.feature_names_out_ = list(out.columns)
        return out

    def fit_transform(self, X, y=None, **fit_params):
        if y is None:
            raise ValueError("OutOfFoldTargetEncoder needs y")
        self.fit(X, y)
        out = X.copy()
        y = np.asarray(y, dtype=float)
        kf = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for c in self.columns:
            enc = np.empty(len(X))
            for tr, va in kf.split(X):
                m, prior = self._stats(X[c].iloc[tr], y[tr])
                enc[va] = X[c].iloc[va].map(m).astype(float).fillna(prior).values
            out[c + self.suffix] = enc
        self.feature_names_out_ = list(out.columns)
        return out

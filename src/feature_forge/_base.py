import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FrameTransformer(BaseEstimator, TransformerMixin):
    """Base class: pandas DataFrame in, pandas DataFrame out, with feature names for pipelines."""

    def fit(self, X, y=None):
        self._check(X)
        self.feature_names_in_ = list(X.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_out_)

    @staticmethod
    def _check(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("feature-forge transformers expect a pandas DataFrame")

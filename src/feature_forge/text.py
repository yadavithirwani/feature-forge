from ._base import FrameTransformer


class TextStats(FrameTransformer):
    """Cheap, surprisingly useful text features: length, words, digits, caps, punctuation."""

    def __init__(self, columns):
        self.columns = columns

    def transform(self, X):
        self._check(X)
        out = X.copy()
        for c in self.columns:
            s = out[c].fillna("").astype(str)
            n = s.str.len().clip(lower=1)
            out[f"{c}_len"] = s.str.len()
            out[f"{c}_words"] = s.str.split().str.len()
            out[f"{c}_digit_ratio"] = s.str.count(r"\d") / n
            out[f"{c}_upper_ratio"] = s.str.count(r"[A-Z]") / n
            out[f"{c}_exclaims"] = s.str.count("!")
            out[f"{c}_has_url"] = s.str.contains(r"https?://", regex=True).astype(int)
        self.feature_names_out_ = list(out.columns)
        return out

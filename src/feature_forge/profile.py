import pandas as pd


def quick_profile(df: pd.DataFrame, rare_frac: float = 0.01) -> pd.DataFrame:
    """One row per column: type, missing %, cardinality, and a suggested feature-forge transformer."""
    rows = []
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        kind = ("boolean" if pd.api.types.is_bool_dtype(s) or set(s.dropna().unique()) <= {0, 1} else
                "datetime" if pd.api.types.is_datetime64_any_dtype(s) else
                "numeric" if pd.api.types.is_numeric_dtype(s) else
                "text" if s.dropna().astype(str).str.len().mean() > 30 else "categorical")
        hint = {"datetime": "DateTimeFeatures", "text": "TextStats"}.get(kind, "")
        if kind == "numeric":
            hint = "SafeLog" if s.min() >= 0 and s.skew() > 2 else ""
        if kind == "categorical":
            hint = "OutOfFoldTargetEncoder / FrequencyEncoder" if nun > 20 else "one-hot"
            if (s.value_counts(normalize=True) < rare_frac).any():
                hint = "RareCategoryGrouper, then " + hint
        if nun <= 1:
            hint = "DropConstant"
        rows.append({"column": c, "kind": kind, "missing_%": round(100 * s.isna().mean(), 1),
                     "n_unique": nun, "suggestion": hint})
    return pd.DataFrame(rows).set_index("column")

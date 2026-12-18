import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline

import feature_forge as ff


@pytest.fixture
def sales():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    return pd.DataFrame({"store": ["A"] * 10 + ["B"] * 10, "date": list(dates) * 2,
                         "units": list(range(10)) + list(range(100, 110))})


def test_datetime_cyclical_wraps_december_to_january():
    df = pd.DataFrame({"d": pd.to_datetime(["2026-12-31", "2026-01-01"])})
    out = ff.DateTimeFeatures(["d"]).fit_transform(df)
    assert "d" not in out and {"d_month", "d_is_weekend", "d_month_sin"} <= set(out.columns)
    dist = np.hypot(*(out[["d_month_sin", "d_month_cos"]].iloc[0] - out[["d_month_sin", "d_month_cos"]].iloc[1]))
    assert dist < 0.6  # Dec and Jan are neighbours on the circle


def test_lags_are_per_group_and_leak_free(sales):
    out = ff.LagRollingFeatures("units", "date", group_cols=["store"], lags=[1], windows=[3], stats=["mean"]).fit_transform(sales)
    b = out[out.store == "B"].sort_values("date")
    assert np.isnan(b["units_lag1"].iloc[0])           # no bleed from store A
    assert b["units_lag1"].iloc[1] == 100
    assert b["units_roll3_mean"].iloc[3] == np.mean([100, 101, 102])  # excludes current row (103)
    assert list(out.index) == list(sales.index)        # caller's order preserved


def test_lags_without_groups():
    df = pd.DataFrame({"t": range(5), "y": [1.0, 2, 3, 4, 5]})
    out = ff.LagRollingFeatures("y", "t", lags=[2], windows=[2], stats=["mean"]).fit_transform(df)
    assert out["y_lag2"].tolist()[2:] == [1, 2, 3]
    assert out["y_roll2_mean"].iloc[3] == 2.5


def test_rare_grouper_handles_unseen():
    tr = pd.DataFrame({"c": ["a"] * 98 + ["b", "c"]})
    g = ff.RareCategoryGrouper(["c"], min_frac=0.05).fit(tr)
    assert g.transform(pd.DataFrame({"c": ["a", "b", "zzz"]}))["c"].tolist() == ["a", "__rare__", "__rare__"]


def test_frequency_encoder():
    tr = pd.DataFrame({"c": ["a", "a", "b", "b", "b", "c"]})
    out = ff.FrequencyEncoder(["c"], normalize=False).fit(tr).transform(pd.DataFrame({"c": ["b", "new"]}))
    assert out["c_freq"].tolist() == [3.0, 0.0]


def test_target_encoder_out_of_fold_does_not_leak():
    # each category appears once: in-sample encoding would equal y exactly; OOF must not
    X = pd.DataFrame({"id": [f"u{i}" for i in range(200)]})
    y = np.random.default_rng(0).integers(0, 2, 200)
    out = ff.OutOfFoldTargetEncoder(["id"], smoothing=1.0).fit_transform(X, y)
    assert np.corrcoef(out["id_te"], y)[0, 1] < 0.2


def test_target_encoder_transform_unseen_gets_prior():
    X = pd.DataFrame({"c": ["a", "a", "b", "b"]}); y = [1, 1, 0, 0]
    enc = ff.OutOfFoldTargetEncoder(["c"], smoothing=0.0, n_splits=2).fit(X, y)
    out = enc.transform(pd.DataFrame({"c": ["a", "zzz"]}))
    assert out["c_te"].tolist() == [1.0, 0.5]


def test_ratio_no_inf_and_safelog():
    df = pd.DataFrame({"rev": [10.0, 5.0], "visits": [2, 0], "skew": [-1.0, np.e - 1]})
    out = ff.SafeLog(["skew"]).fit_transform(ff.RatioFeatures([("rev", "visits")]).fit_transform(df))
    assert out["rev_per_visits"].iloc[0] == 5 and np.isnan(out["rev_per_visits"].iloc[1])
    assert out["skew_log"].tolist() == pytest.approx([0.0, 1.0])


def test_text_stats():
    out = ff.TextStats(["t"]).fit_transform(pd.DataFrame({"t": ["WIN $1000 now!!! https://x.co", None]}))
    assert out["t_exclaims"].iloc[0] == 3 and out["t_has_url"].tolist() == [1, 0] and out["t_len"].iloc[1] == 0


def test_selection_and_pipeline():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8.1], "k": [7, 7, 7, 7], "c": [4, 1, 3, 2]})
    pipe = make_pipeline(ff.DropConstant(), ff.DropCorrelated(0.95))
    out = pipe.fit_transform(df)
    assert list(out.columns) == ["a", "c"]
    assert list(pipe.get_feature_names_out()) == ["a", "c"]


def test_quick_profile():
    df = pd.DataFrame({"d": pd.date_range("2026-01-01", periods=50), "k": [1] * 50,
                       "cat": [f"c{i % 30}" for i in range(50)], "x": np.r_[np.ones(49), 1000], "flag": [True, False] * 25})
    p = ff.quick_profile(df)
    assert p.loc["d", "suggestion"] == "DateTimeFeatures"
    assert p.loc["k", "suggestion"] == "DropConstant"
    assert "TargetEncoder" in p.loc["cat", "suggestion"]
    assert p.loc["x", "suggestion"] == "SafeLog"
    assert p.loc["flag", "kind"] == "boolean" and p.loc["flag", "suggestion"] == ""


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        ff.SafeLog(["a"]).fit_transform(np.ones((2, 2)))

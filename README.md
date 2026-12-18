<div align="center">

# 🧮 feature-forge

### Feature engineering you'll reuse on every tabular project

Leak-free lags, out-of-fold target encoding, cyclical dates, rare-category handling and more,<br/>as **scikit-learn transformers** that take and return **pandas DataFrames**.

[![tests](https://github.com/yadavithirwani/feature-forge/actions/workflows/tests.yml/badge.svg)](https://github.com/yadavithirwani/feature-forge/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-compatible-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-in_%26_out-150458?logo=pandas&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Why

Every project re-writes the same feature code, and the same bugs creep in: **lags that leak the future, target encodings that leak the label, December and January treated as far apart**. feature-forge packages the patterns I've reused across forecasting, recommendation and classification work, with tests for the leaks.

## Install

```bash
pip install git+https://github.com/yadavithirwani/feature-forge.git
```

## 30-second tour

```python
import feature_forge as ff
from sklearn.pipeline import make_pipeline

ff.quick_profile(df)            # what is each column, and which transformer should I use?

features = make_pipeline(
    ff.LagRollingFeatures("units", "date", group_cols=["store"], lags=[1, 7], windows=[7, 28]),
    ff.DateTimeFeatures(["date"]),               # year, month, weekday, weekend, sin/cos cycles
    ff.RareCategoryGrouper(["city"], min_frac=0.01),
    ff.OutOfFoldTargetEncoder(["city"]),         # no label leakage on the training set
    ff.DropConstant(),
)
X = features.fit_transform(df, y)
```

Run the full example: `python examples/quickstart.py` (retail demand, 20 features, beats a seasonal-naive baseline by ~45% WAPE).

## What's inside

| Transformer | Does | The bug it prevents |
|---|---|---|
| `LagRollingFeatures` | per-group lags and rolling mean/std/min/max | rolling windows that include the current row (target leakage) |
| `DateTimeFeatures` | calendar parts + sin/cos cyclical encodings | treating Dec (12) and Jan (1) as maximally different |
| `OutOfFoldTargetEncoder` | smoothed mean-target encoding, out-of-fold on train | each row "seeing" its own label, so validation scores look too good |
| `RareCategoryGrouper` | folds rare and unseen categories into `__rare__` | crashes and noise from categories seen 3 times |
| `FrequencyEncoder` | category → frequency in training data | high-cardinality one-hot explosions |
| `RatioFeatures` | `a / b` features | `inf` values from division by zero |
| `SafeLog` | `log1p` with clipping | `NaN` from negative values in skewed columns |
| `TextStats` | length, words, digit/upper ratios, `!`, URLs | ignoring cheap signals in free text |
| `DropConstant` / `DropCorrelated` | remove useless or redundant columns | wasted compute and unstable coefficients |
| `quick_profile` | one-row-per-column profile with suggestions | starting feature work blind |

All transformers support `get_feature_names_out()` and work inside `Pipeline` / `ColumnTransformer`.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

Contributions welcome: new transformers should come with a test that proves they don't leak.

---

<div align="center">Made by <a href="https://www.linkedin.com/in/yadavi/">Yadavi Thirwani</a> · ⭐ if it saved you an afternoon</div>

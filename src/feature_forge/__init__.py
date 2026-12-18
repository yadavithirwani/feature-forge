"""feature-forge: reusable, scikit-learn-compatible feature engineering for tabular and time-series data."""
from .datetime import DateTimeFeatures
from .timeseries import LagRollingFeatures
from .encoding import RareCategoryGrouper, FrequencyEncoder, OutOfFoldTargetEncoder
from .numeric import RatioFeatures, SafeLog
from .text import TextStats
from .selection import DropConstant, DropCorrelated
from .profile import quick_profile

__all__ = ["DateTimeFeatures", "LagRollingFeatures", "RareCategoryGrouper", "FrequencyEncoder",
           "OutOfFoldTargetEncoder", "RatioFeatures", "SafeLog", "TextStats", "DropConstant",
           "DropCorrelated", "quick_profile"]
__version__ = "0.1.0"

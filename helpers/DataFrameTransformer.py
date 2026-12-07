from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class DataFrameTransformer:
    """Helper class for numerical DataFrame transformations with method chaining."""

    def __init__(self, df: pd.DataFrame, copy: bool = True) -> None:
        self.df = df.copy() if copy else df
        self._steps: list[dict[str, Any]] = []

    def min_max_scale(
        self,
        columns: str | list[str] | None = None,
        feature_range: tuple[float, float] = (0.0, 1.0),
    ) -> DataFrameTransformer:
        """Scale numeric columns to a given range (default [0, 1])."""
        low, high = feature_range
        if low >= high:
            raise ValueError("feature_range minimum must be strictly less than maximum.")

        target_cols = self._resolve_numeric_columns(columns)
        params: dict[str, dict[str, float]] = {}

        for col in target_cols:
            series = self.df[col].astype(float)
            col_min = float(series.min())
            col_max = float(series.max())
            params[col] = {"min": col_min, "max": col_max, "low": low, "high": high}
            self.df[col] = self._apply_min_max(series, col_min, col_max, low, high)

        self._steps.append({"type": "min_max", "params": params})
        return self

    def standardize(
        self,
        columns: str | list[str] | None = None,
        ddof: int = 0,
    ) -> DataFrameTransformer:
        """Standardize numeric columns to zero mean and unit variance (Z-score)."""
        target_cols = self._resolve_numeric_columns(columns)
        params: dict[str, dict[str, float]] = {}

        for col in target_cols:
            series = self.df[col].astype(float)
            mean = float(series.mean())
            std = float(series.std(ddof=ddof))
            params[col] = {"mean": mean, "std": std}
            self.df[col] = self._apply_standardize(series, mean, std)

        self._steps.append({"type": "standardize", "params": params})
        return self

    def robust_scale(
        self,
        columns: str | list[str] | None = None,
        quantile_range: tuple[float, float] = (0.25, 0.75),
    ) -> DataFrameTransformer:
        """Scale numeric columns using median and interquartile range (IQR)."""
        q_low, q_high = quantile_range
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError("quantile_range must satisfy 0.0 <= q_low < q_high <= 1.0.")

        target_cols = self._resolve_numeric_columns(columns)
        params: dict[str, dict[str, float]] = {}

        for col in target_cols:
            series = self.df[col].astype(float)
            median = float(series.median())
            iqr = float(series.quantile(q_high) - series.quantile(q_low))
            params[col] = {"median": median, "iqr": iqr}
            self.df[col] = self._apply_robust(series, median, iqr)

        self._steps.append({"type": "robust", "params": params})
        return self

    def log_transform(
        self,
        columns: str | list[str] | None = None,
        use_log1p: bool = True,
        auto_shift: bool = False,
    ) -> DataFrameTransformer:
        """Apply log transformation (log1p or natural log) to numeric columns.

        Args:
            columns: Column(s) to transform, or None for all numeric columns.
            use_log1p: If True, computes log(1 + x), safely handling zeros.
            auto_shift: If True, shifts values upward when negatives/zeros exist.
        """
        target_cols = self._resolve_numeric_columns(columns)
        params: dict[str, dict[str, Any]] = {}

        for col in target_cols:
            series = self.df[col].astype(float)
            min_val = float(series.min())
            shift = 0.0

            if use_log1p and min_val < 0:
                if not auto_shift:
                    raise ValueError(
                        f"Column '{col}' contains negative values (min={min_val}). "
                        "Set auto_shift=True to shift values before log1p."
                    )
                shift = abs(min_val)
            elif not use_log1p and min_val <= 0:
                if not auto_shift:
                    raise ValueError(
                        f"Column '{col}' contains zero or negative values (min={min_val}). "
                        "Set use_log1p=True or auto_shift=True."
                    )
                shift = abs(min_val) + 1.0

            params[col] = {"use_log1p": use_log1p, "shift": shift}
            self.df[col] = self._apply_log(series, use_log1p, shift)

        self._steps.append({"type": "log", "params": params})
        return self

    def transform(self, new_df: pd.DataFrame) -> pd.DataFrame:
        """Apply all fitted transformations to a new DataFrame (e.g., test set)."""
        result = new_df.copy()

        for step in self._steps:
            step_type = step["type"]
            for col, p in step["params"].items():
                if col not in result.columns:
                    raise KeyError(f"Expected column '{col}' not found in new DataFrame.")
                series = result[col].astype(float)

                if step_type == "min_max":
                    result[col] = self._apply_min_max(
                        series, p["min"], p["max"], p["low"], p["high"]
                    )
                elif step_type == "standardize":
                    result[col] = self._apply_standardize(series, p["mean"], p["std"])
                elif step_type == "robust":
                    result[col] = self._apply_robust(series, p["median"], p["iqr"])
                elif step_type == "log":
                    result[col] = self._apply_log(series, p["use_log1p"], p["shift"])

        return result

    def get_df(self) -> pd.DataFrame:
        """Return the transformed DataFrame."""
        return self.df

    def _resolve_numeric_columns(self, columns: str | list[str] | None) -> list[str]:
        if columns is None:
            return list(self.df.select_dtypes(include="number").columns)

        target_cols = [columns] if isinstance(columns, str) else list(columns)
        for col in target_cols:
            if col not in self.df.columns:
                raise KeyError(f"Column '{col}' not found in DataFrame.")
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                raise TypeError(f"Column '{col}' must be numeric, got {self.df[col].dtype}.")
        return target_cols

    @staticmethod
    def _apply_min_max(
        series: pd.Series, col_min: float, col_max: float, low: float, high: float
    ) -> pd.Series:
        span = col_max - col_min
        if span == 0:
            return pd.Series(low, index=series.index, dtype=float)
        scaled = (series - col_min) / span
        return scaled * (high - low) + low

    @staticmethod
    def _apply_standardize(series: pd.Series, mean: float, std: float) -> pd.Series:
        if std == 0:
            return pd.Series(0.0, index=series.index, dtype=float)
        return (series - mean) / std

    @staticmethod
    def _apply_robust(series: pd.Series, median: float, iqr: float) -> pd.Series:
        if iqr == 0:
            return pd.Series(0.0, index=series.index, dtype=float)
        return (series - median) / iqr

    @staticmethod
    def _apply_log(series: pd.Series, use_log1p: bool, shift: float) -> pd.Series:
        shifted = series + shift
        return np.log1p(shifted) if use_log1p else np.log(shifted)
    
    
# USAGE    
# train_df = pd.DataFrame(
#     {
#         "age": [22, 35, 58, 41],
#         "income": [32000, 54000, 210000, 61000],  # Right-skewed with outlier
#         "score": [10, 20, 30, 40],
#         "balance": [-50, 0, 120, 500],
#     }
# )

# transformer = (
#     DataFrameTransformer(train_df)
#     .log_transform(columns="income", use_log1p=True)
#     .log_transform(columns="balance", use_log1p=True, auto_shift=True)
#     .standardize(columns=["age", "income"])
#     .min_max_scale(columns="score", feature_range=(0, 1))
#     .robust_scale(columns="balance")
# )

# transformed_train = transformer.get_df()

# # Apply the exact same learned parameters to a test set
# test_df = pd.DataFrame(
#     {"age": [30], "income": [75000], "score": [25], "balance": [100]}
# )
# transformed_test = transformer.transform(test_df)
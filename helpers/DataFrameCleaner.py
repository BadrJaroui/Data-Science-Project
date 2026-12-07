from __future__ import annotations

import pandas as pd


class DataFrameCleaner:
    """Helper class for cleaning pandas DataFrames with method chaining."""

    def __init__(self, df: pd.DataFrame, copy: bool = True) -> None:
        self.df = df.copy() if copy else df

    def clean_column_names(self, lowercase: bool = False) -> DataFrameCleaner:
        """Strip leading/trailing whitespace and replace internal spaces with underscores."""
        cols = (
            self.df.columns.astype(str)
            .str.strip()
            .str.replace(r"\s+", "_", regex=True)
        )
        if lowercase:
            cols = cols.str.lower()
        self.df.columns = cols
        return self

    def clean_string_whitespace(
        self,
        columns: str | list[str] | None = None,
        collapse_internal: bool = False,
    ) -> DataFrameCleaner:
        """Remove leading/trailing whitespace from string columns.

        Args:
            columns: Single column name, list of column names, or None to process all string columns.
            collapse_internal: If True, also collapses consecutive internal spaces into a single space.
        """
        if columns is None:
            target_cols = list(self.df.columns)
        elif isinstance(columns, str):
            target_cols = [columns]
        else:
            target_cols = list(columns)

        for col in target_cols:
            if col not in self.df.columns:
                raise KeyError(f"Column '{col}' not found in DataFrame.")

            series = self.df[col]
            if not self._is_string_column(series):
                continue

            if series.dtype == "object":
                # .map() preserves non-string values and NaNs in mixed object columns
                if collapse_internal:
                    self.df[col] = series.map(
                        lambda x: " ".join(x.split()) if isinstance(x, str) else x
                    )
                else:
                    self.df[col] = series.map(
                        lambda x: x.strip() if isinstance(x, str) else x
                    )
            else:
                # Vectorized path for dedicated pandas StringDtype columns
                cleaned = series.str.strip()
                if collapse_internal:
                    cleaned = cleaned.str.replace(r"\s+", " ", regex=True)
                self.df[col] = cleaned

        return self

    def drop_columns(
        self, columns: str | list[str], ignore_missing: bool = True
    ) -> DataFrameCleaner:
        """Drop one or more columns from the DataFrame."""
        cols_to_drop = [columns] if isinstance(columns, str) else list(columns)
        errors = "ignore" if ignore_missing else "raise"
        self.df = self.df.drop(columns=cols_to_drop, errors=errors)
        return self

    def select_features(self, columns: list[str]) -> DataFrameCleaner:
        """Retain only the specified feature columns in the given order."""
        missing = [col for col in columns if col not in self.df.columns]
        if missing:
            raise KeyError(f"Feature columns not found in DataFrame: {missing}")
        self.df = self.df[columns].copy()
        return self

    def get_df(self) -> pd.DataFrame:
        """Return the cleaned DataFrame."""
        return self.df

    @staticmethod
    def _is_string_column(series: pd.Series) -> bool:
        """Return True if the Series has a string dtype or contains string values."""
        if not pd.api.types.is_string_dtype(series):
            return False
        if series.dtype == "object":
            non_null = series.dropna()
            return not non_null.empty and non_null.map(
                lambda x: isinstance(x, str)
            ).any()
        return True
    
    
    
    
# USAGE
# raw_df = pd.DataFrame(
#     {
#         "  First Name ": ["  Alice ", "Bob  ", "  Charlie"],
#         "Last   Name": [" Smith", "Jones  ", " Brown "],
#         "Age ": [29, 34, 41],
#         "Unused Notes": ["temp", "drop me", "ignore"],
#     }
# )

# cleaned_df = (
#     DataFrameCleaner(raw_df)
#     .clean_column_names()
#     .clean_string_whitespace(columns=["First_Name", "Last_Name", "Age"])  # Skips 'Age' safely
#     .drop_columns("Unused_Notes")
#     .select_features(["First_Name", "Last_Name", "Age"])
#     .get_df()
# )
"""Train-fitted behavioral feature preprocessing and block normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


BLOCK_COLUMNS = {
    "scale_frequency": ["monthly_spend", "monthly_tx_count", "average_check"],
    "regularity": ["active_month_share", "spend_stability"],
    "channels": ["online_share", "nfc_share"],
}
DEFAULT_WEIGHTS = {
    "scale_frequency": 1.0,
    "categories": 1.0,
    "regularity": 1.0,
    "channels": 1.0,
}
LOG_COLUMNS = {"monthly_spend", "monthly_tx_count", "average_check"}
_EPS = 1e-12


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64, copy=True)


@dataclass
class BehaviorPreprocessor:
    """Train-only clipping, imputation and block normalization."""

    category_transform: str = "direct"
    block_weights: dict[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())
    feature_columns_: list[str] = field(default_factory=list, init=False)
    block_columns_: dict[str, list[str]] = field(default_factory=dict, init=False)
    statistics_: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    dropped_all_missing_: list[str] = field(default_factory=list, init=False)
    dropped_constant_: list[str] = field(default_factory=list, init=False)
    matrix_columns_: list[str] = field(default_factory=list, init=False)

    def fit(self, frame: pd.DataFrame) -> "BehaviorPreprocessor":
        if self.category_transform not in {"direct", "sqrt"}:
            raise ValueError("category_transform must be direct or sqrt")
        if any(not np.isfinite(v) or v < 0 for v in self.block_weights.values()):
            raise ValueError("block weights must be finite and nonnegative")
        categories = sorted(c for c in frame if c.startswith("cat_share_"))
        groups = {**BLOCK_COLUMNS, "categories": categories}
        self.feature_columns_ = [c for cols in groups.values() for c in cols]
        missing = [c for c in self.feature_columns_ if c not in frame]
        if missing:
            raise ValueError(f"missing model columns: {missing}")
        if not categories:
            raise ValueError("at least one cat_share_<category_id> column is required")
        self.block_columns_ = {}
        self.statistics_ = {}
        self.dropped_all_missing_ = []
        self.dropped_constant_ = []
        self.matrix_columns_ = []
        for block, columns in groups.items():
            retained: list[str] = []
            arrays: list[np.ndarray] = []
            medians: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for column in columns:
                values = _numeric_column(frame, column)
                values[~np.isfinite(values)] = np.nan
                if np.isnan(values).all():
                    self.dropped_all_missing_.append(column)
                    continue
                if column in LOG_COLUMNS:
                    values = np.log1p(np.maximum(values, 0))
                elif block in {"categories", "channels"} or column == "active_month_share":
                    values = np.clip(values, 0, 1)
                elif column == "spend_stability":
                    values = np.maximum(values, 0)
                median = float(np.nanmedian(values))
                values = np.where(np.isnan(values), median, values)
                if block in {"scale_frequency", "regularity"}:
                    low, high = np.quantile(values, [0.01, 0.99])
                    values = np.clip(values, low, high)
                else:
                    low, high = (0.0, 1.0)
                if block == "categories" and self.category_transform == "sqrt":
                    values = np.sqrt(values)
                if float(np.var(values)) <= _EPS:
                    self.dropped_constant_.append(column)
                    continue
                retained.append(column)
                arrays.append(values)
                medians.append(median)
                lows.append(float(low))
                highs.append(float(high))
            self.block_columns_[block] = retained
            if not retained:
                continue
            matrix = np.column_stack(arrays)
            center = matrix.mean(axis=0)
            if block == "categories":
                # One scale for all shares avoids amplifying individual rare categories.
                scale = np.ones(len(retained), dtype=np.float64)
                norm = float(np.sqrt(np.var(matrix, axis=0).sum()))
            else:
                scale = matrix.std(axis=0)
                norm = float(np.sqrt(len(retained)))
            self.statistics_[block] = {
                "median": np.asarray(medians),
                "low": np.asarray(lows),
                "high": np.asarray(highs),
                "center": center,
                "scale": scale,
                "norm": max(norm, _EPS),
            }
            self.matrix_columns_.extend(retained)
        if not self.matrix_columns_:
            raise ValueError("all model features are missing or constant")
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns_ if c not in frame]
        if missing:
            raise ValueError(f"missing model columns: {missing}")
        parts: list[np.ndarray] = []
        for block, columns in self.block_columns_.items():
            if not columns:
                continue
            stats = self.statistics_[block]
            matrix = np.column_stack([_numeric_column(frame, c) for c in columns])
            matrix[~np.isfinite(matrix)] = np.nan
            for index, column in enumerate(columns):
                col = matrix[:, index]
                if column in LOG_COLUMNS:
                    col = np.log1p(np.maximum(col, 0))
                elif block in {"categories", "channels"} or column == "active_month_share":
                    col = np.clip(col, 0, 1)
                elif column == "spend_stability":
                    col = np.maximum(col, 0)
                col = np.where(np.isnan(col), stats["median"][index], col)
                col = np.clip(col, stats["low"][index], stats["high"][index])
                if block == "categories" and self.category_transform == "sqrt":
                    col = np.sqrt(col)
                matrix[:, index] = col
            transformed = (matrix - stats["center"]) / stats["scale"]
            transformed *= self.block_weights.get(block, 1.0) / stats["norm"]
            parts.append(transformed)
        result = np.hstack(parts)
        if not np.isfinite(result).all():
            raise ValueError("preprocessed matrix contains non-finite values")
        return result

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    def schema(self) -> dict[str, Any]:
        return {
            "source_period": "2024-01-01 <= transaction_date < 2025-01-01",
            "selection": "Only behavioral columns listed here; all other columns ignored",
            "feature_columns": self.feature_columns_,
            "block_columns": self.block_columns_,
            "matrix_columns": self.matrix_columns_,
            "dropped_all_missing": self.dropped_all_missing_,
            "dropped_constant": self.dropped_constant_,
            "category_transform": self.category_transform,
            "block_weights": self.block_weights,
            "block_normalization": "Per-feature z-score except categories; categories centered and scaled by square root of total block variance; each block divided by sqrt(number of features), except categories already normalized by total variance",
            "missing_values": "Unknown active-customer feature values imputed with train median; no-spend customers assigned -1 before model",
            "inactivity_rule": "annual_spend or monthly_spend > 0",
        }



"""
Augury ML Analyst — Preprocessing Pipeline
Phase 2: CSV ingestion, validation, cleaning, encoding, scaling.
"""

import re

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

RANGE_PATTERN = re.compile(r'^[<>]=?\d+|^\d+-\d+$')


class DatasetTooLargeError(Exception):
    """Raised when uploaded dataset exceeds size constraints."""
    pass


class TooManyColumnsError(Exception):
    """Raised when uploaded dataset exceeds 100 columns."""
    pass


MAX_ROWS = 10_000
MAX_COLUMNS = 100
LARGE_THRESHOLD = 5000


def load_and_validate(filepath):
    """
    Load a CSV file, validate row/column limits, and return
    the raw DataFrame along with metadata.

    Returns:
        dict with keys:
            - df: raw pandas DataFrame
            - filename: basename of file
            - n_rows: int
            - n_cols: int
            - columns: list of column names
            - col_types: dict {col_name: 'numeric' | 'categorical'}
            - size_category: 'small' | 'large'
            - log: list of terminal log strings
    """
    log = []

    # Read with nrows cap to avoid memory issues
    df = pd.read_csv(filepath, nrows=MAX_ROWS + 1)

    actual_rows = len(df)

    # Check if file has more rows than allowed
    if actual_rows > MAX_ROWS:
        raise DatasetTooLargeError(
            f"[ERROR] Dataset exceeds 10,000 row limit "
            f"({actual_rows}+ rows detected). "
            f"Please reduce your dataset and re-upload."
        )

    # Trim to exactly MAX_ROWS (handles the +1 probe row)
    df = df.head(MAX_ROWS)
    actual_rows = len(df)

    # Column count check
    if len(df.columns) > MAX_COLUMNS:
        raise TooManyColumnsError(
            f"[ERROR] Dataset exceeds 100 column limit "
            f"({len(df.columns)} columns detected). "
            f"Please reduce your columns and re-upload."
        )

    log.append(f"[AUGURY] Dataset loaded: {actual_rows} rows × {len(df.columns)} cols")

    # Detect column types
    col_types = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            col_types[col] = 'numeric'
        else:
            col_types[col] = 'categorical'

    n_numeric = sum(1 for v in col_types.values() if v == 'numeric')
    n_categorical = sum(1 for v in col_types.values() if v == 'categorical')
    log.append(f"[AUGURY] Detected {n_numeric} numeric, {n_categorical} categorical columns")

    # Size category
    size_category = 'large' if actual_rows > LARGE_THRESHOLD else 'small'
    if size_category == 'large':
        log.append(
            f"[WARNING] Large dataset detected ({actual_rows} rows > {LARGE_THRESHOLD}). "
            f"Performance-safe model variants will be applied during training."
        )
    else:
        log.append(f"[AUGURY] Dataset size: NORMAL (≤{LARGE_THRESHOLD} rows)")

    # Report missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing > 0:
        log.append(f"[WARNING] {total_missing} missing values detected across {(missing > 0).sum()} columns")
    else:
        log.append("[AUGURY] No missing values detected")

    return {
        'df': df,
        'n_rows': actual_rows,
        'n_cols': len(df.columns),
        'columns': list(df.columns),
        'col_types': col_types,
        'size_category': size_category,
        'log': log,
    }


def preprocess(df, target_column):
    """
    Clean the dataset: impute missing values, encode categoricals,
    and split features from target.

    Args:
        df: raw pandas DataFrame
        target_column: name of the column to predict

    Returns:
        dict with keys:
            - X: feature DataFrame (encoded, numeric)
            - y: target Series
            - feature_names: list of final feature column names
            - log: list of terminal log strings
    """
    log = []

    # Separate target
    y = df[target_column].copy()
    X = df.drop(columns=[target_column]).copy()
    X_original = X.copy()

    log.append(f"[AUGURY] Target column: '{target_column}'")
    log.append(f"[AUGURY] Features: {len(X.columns)} columns")

    # --- Impute missing values ---
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Detect range-string patterns in categorical columns
    for col in categorical_cols:
        sample_vals = df[col].dropna().astype(str).head(5).tolist()
        if any(RANGE_PATTERN.match(v) for v in sample_vals):
            log.append(
                f"[AUGURY] Column '{col}' contains range-string values "
                f"(e.g. '<=30', '31-40'). Treated as categorical and one-hot encoded."
            )

    # Numeric: mean imputation
    for col in numeric_cols:
        if X[col].isnull().any():
            mean_val = X[col].mean()
            X[col] = X[col].fillna(mean_val)
            log.append(f"[AUGURY] Imputed '{col}' (numeric) with mean={mean_val:.4f}")

    # Categorical: mode imputation
    for col in categorical_cols:
        if X[col].isnull().any():
            mode_val = X[col].mode()[0] if not X[col].mode().empty else 'UNKNOWN'
            X[col] = X[col].fillna(mode_val)
            log.append(f"[AUGURY] Imputed '{col}' (categorical) with mode='{mode_val}'")

    # Impute target if needed
    if y.isnull().any():
        if pd.api.types.is_numeric_dtype(y):
            y = y.fillna(y.mean())
            log.append(f"[WARNING] Target column had missing values — imputed with mean")
        else:
            mode_val = y.mode()[0] if not y.mode().empty else 'UNKNOWN'
            y = y.fillna(mode_val)
            log.append(f"[WARNING] Target column had missing values — imputed with mode")

    # --- One-Hot Encode categorical features ---
    HIGH_CARDINALITY_THRESHOLD = 20
    if categorical_cols:
        # Filter out high-cardinality columns
        filtered_categorical = []
        dropped_categorical = []
        for col in categorical_cols:
            if X[col].nunique() <= HIGH_CARDINALITY_THRESHOLD:
                filtered_categorical.append(col)
            else:
                dropped_categorical.append(col)
                log.append(
                    f"[WARNING] Column '{col}' dropped: {X[col].nunique()} unique "
                    f"values exceeds cardinality limit of {HIGH_CARDINALITY_THRESHOLD}. "
                    f"Consider label encoding or feature engineering this column."
                )

        X = X.drop(columns=dropped_categorical)
        if filtered_categorical:
            log.append(f"[AUGURY] One-Hot Encoding {len(filtered_categorical)} categorical feature(s): {filtered_categorical}")
            X = pd.get_dummies(X, columns=filtered_categorical, drop_first=False)

    # Guard against any remaining non-numeric columns after encoding
    non_numeric_remaining = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_remaining:
        log.append(
            f"[WARNING] Dropping non-numeric columns after encoding: {non_numeric_remaining}"
        )
        X = X.drop(columns=non_numeric_remaining)

    # FIX: If all categorical columns were dropped by cardinality filter,
    # retry with relaxed threshold so we don't produce an empty X.
    if X.shape[1] == 0 and categorical_cols:
        remaining_cat = [c for c in categorical_cols if c in X_original.columns]
        if remaining_cat:
            max_unique = max(X_original[c].nunique() for c in remaining_cat)
            log.append(
                f"[WARNING] All columns exceeded cardinality limit. "
                f"Retrying with relaxed threshold={max_unique}."
            )
            surviving = [c for c in remaining_cat
                         if X_original[c].nunique() <= max_unique]
            X = pd.get_dummies(X_original[surviving], drop_first=False)

    # Guard: if X is empty after all processing, raise a clear error
    if X.shape[1] == 0:
        raise ValueError(
            "[ERROR] No usable feature columns remain after preprocessing. "
            "All categorical columns may have exceeded the cardinality limit "
            f"of {HIGH_CARDINALITY_THRESHOLD} unique values, or all columns "
            "failed encoding. Check your dataset structure."
        )

    feature_names = list(X.columns)
    log.append(f"[AUGURY] Final feature set: {len(feature_names)} columns after encoding")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names, index=X.index)
    log.append("[AUGURY] Features standardized with StandardScaler")

    return {
        'X': X_scaled,
        'y': y,
        'feature_names': feature_names,
        'scaler': scaler,
        'log': log,
    }


def detect_task_type(y):
    """Auto-detect whether the target is classification or regression."""
    if hasattr(y, 'dtype'):
        if str(y.dtype) in ['object', 'category']:
            # Check if it's actually numeric stored as string
            try:
                pd.to_numeric(y)
                # Succeeded — treat as numeric, fall through to ratio check
            except (ValueError, TypeError):
                return 'classification'
    unique_ratio = y.nunique() / len(y)
    if y.nunique() <= 20 and unique_ratio < 0.05:
        return 'classification'
    return 'regression'

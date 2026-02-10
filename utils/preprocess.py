import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --- Helpers to detect column types ---
def is_integer_column(series):
    return pd.api.types.is_integer_dtype(series)

def is_float_column(series):
    return pd.api.types.is_float_dtype(series)

def is_categorical_column(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series)

# --- Dataset analysis ---
def analyze_dataset(df):
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict()
    }

def get_column_metadata(df):
    metadata = {}
    for col in df.columns:
        metadata[col] = {
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isnull().sum()),
            "unique": int(df[col].nunique())
        }
    return metadata

# --- Conditional mode fallback ---
def conditional_mode(df, target_col, row):
    filtered = df.copy()
    for col in df.columns:
        if col != target_col and not pd.isna(row[col]):
            filtered = filtered[filtered[col] == row[col]]
    if filtered[target_col].dropna().empty:
        return df[target_col].mode()[0]
    return filtered[target_col].mode()[0]

# --- Regression imputation (integer-safe) ---
def ml_regression_impute(df, target_col, semantic_type):
    train = df[df[target_col].notna()]
    test = df[df[target_col].isna()]

    if train.empty or test.empty:
        return

    original_dtype = df[target_col].dtype
    is_integer = semantic_type == "int"
    nan_indices = test.index

    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test = test.drop(columns=[target_col])

    # Encode categorical predictors
    X_train = pd.get_dummies(X_train, drop_first=True)
    X_test = pd.get_dummies(X_test, drop_first=True)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    # Train model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Predict and cast
    preds = model.predict(X_test)
    if is_integer:
        preds = np.rint(preds).astype("int64")
    else:
        preds = preds.astype(original_dtype)

    # Fill only missing values
    df.loc[nan_indices, target_col] = preds

# --- Classification imputation ---
def ml_classification_impute(df, target_col):
    known = df[df[target_col].notna()]
    unknown = df[df[target_col].isna()]

    if len(known) < 50 or known[target_col].nunique() > 30:
        return False  # fallback if too small or too many classes

    le = LabelEncoder()
    y = le.fit_transform(known[target_col])
    X = known.drop(columns=[target_col])
    X_test = unknown.drop(columns=[target_col])

    # Encode categorical predictors
    X = pd.get_dummies(X, drop_first=True)
    X_test = pd.get_dummies(X_test, drop_first=True)
    X_test = X_test.reindex(columns=X.columns, fill_value=0)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    preds = model.predict(X_test)
    decoded = le.inverse_transform(preds)

    df.loc[unknown.index, target_col] = decoded
    return True

# --- Main imputation with chunking & optional progress callback ---
def ml_impute(df, original_schema, chunk_size=None, progress_callback=None):
    """
    df: pandas DataFrame
    chunk_size: int, number of rows per chunk for large datasets
    progress_callback: function taking (current_chunk_index, total_chunks) for Streamlit progress bar
    """
    df = df.copy()

    if chunk_size and len(df) > chunk_size:
        cleaned_chunks = []
        total_chunks = (len(df) + chunk_size - 1) // chunk_size
        for i, start in enumerate(range(0, len(df), chunk_size)):
            chunk = df.iloc[start:start+chunk_size].copy()
            cleaned_chunk = _ml_impute_chunk(chunk, original_schema)
            cleaned_chunks.append(cleaned_chunk)
            if progress_callback:
                progress_callback(i + 1, total_chunks)
        return pd.concat(cleaned_chunks, ignore_index=True)

    return _ml_impute_chunk(df)

# --- Internal function for single chunk ---
def _ml_impute_chunk(df, original_schema):
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue

        if original_schema[col] in ("int", "float"):
            ml_regression_impute(df, col, original_schema[col])
        elif is_categorical_column(df[col]):
            success = ml_classification_impute(df, col)
            if not success:
                for idx, row in df[df[col].isna()].iterrows():
                    df.at[idx, col] = conditional_mode(df, col, row)
    return df

import pandas as pd
import numpy as np
from utils.preprocess import analyze_dataset, get_column_metadata
from utils.llm import call_llm
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

SYSTEM_PROMPT = """
You are a senior data scientist.
Analyze dataset schema and missing values.
Decide ML strategies.
Do NOT generate values.
Return structured reasoning only.
"""

CHUNK_SIZE = 50000  # Adjust for very large datasets

# --- Determine original schema ---
def get_original_schema(df):
    schema = {}
    for col in df.columns:
        non_null = df[col].dropna()
        if non_null.empty:
            schema[col] = "float"  # default if fully empty
            continue

        # Numeric
        if pd.api.types.is_numeric_dtype(non_null):
            if (non_null % 1 == 0).all():
                schema[col] = "int"
            else:
                schema[col] = "float"
        else:
            schema[col] = "str"
    return schema

# --- ML regression imputation (integer-safe) ---
def ml_regression_impute(df, target_col, original_schema):
    train = df[df[target_col].notna()]
    test = df[df[target_col].isna()]

    if train.empty or test.empty:
        return

    nan_indices = test.index
    is_integer = original_schema[target_col] == "int"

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

    # Predict
    preds = model.predict(X_test)

    # Assign predictions safely
    df.loc[nan_indices, target_col] = preds
    if is_integer:
        # Round and cast to pandas nullable integer
        df[target_col] = df[target_col].round().astype("Int64")
    else:
        df[target_col] = df[target_col].astype(original_schema[target_col])

# --- ML classification imputation ---
def ml_classification_impute(df, target_col):
    known = df[df[target_col].notna()]
    unknown = df[df[target_col].isna()]

    if len(known) < 50 or known[target_col].nunique() > 30:
        return False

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

# --- Conditional mode fallback ---
def conditional_mode(df, target_col, row):
    filtered = df.copy()
    for col in df.columns:
        if col != target_col and not pd.isna(row[col]):
            filtered = filtered[filtered[col] == row[col]]
    if filtered[target_col].dropna().empty:
        return df[target_col].mode()[0]
    return filtered[target_col].mode()[0]

# --- Chunked imputation ---
def _ml_impute_chunk(df, original_schema):
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            ml_regression_impute(df, col, original_schema)
        else:
            success = ml_classification_impute(df, col)
            if not success:
                # fallback to mode
                for idx, row in df[df[col].isna()].iterrows():
                    df.at[idx, col] = conditional_mode(df, col, row)
    return df

def ml_impute(df, original_schema, chunk_size=None, progress_callback=None):
    df = df.copy()
    if chunk_size and len(df) > chunk_size:
        cleaned_chunks = []
        total_chunks = (len(df) + chunk_size - 1) // chunk_size
        for i, start in enumerate(range(0, len(df), chunk_size)):
            chunk = df.iloc[start:start+chunk_size].copy()
            cleaned_chunks.append(_ml_impute_chunk(chunk, original_schema))
            if progress_callback:
                progress_callback(i + 1, total_chunks)
        return pd.concat(cleaned_chunks, ignore_index=True)
    else:
        return _ml_impute_chunk(df, original_schema)

# --- Run agent ---
def run_agent(file_path, progress_callback=None):
    df = pd.read_csv(file_path)

    # Determine original schema before any imputation
    original_schema = get_original_schema(df)

    # Dataset analysis
    analysis = analyze_dataset(df)
    metadata = get_column_metadata(df)

    # LLM suggestions
    llm_response = call_llm(SYSTEM_PROMPT, f"Dataset metadata:\n{metadata}")

    # Imputation
    cleaned_df = ml_impute(df, original_schema, chunk_size=CHUNK_SIZE, progress_callback=progress_callback)

    # Ensure final dtypes match original schema
    for col, dtype in original_schema.items():
        if dtype == "int":
            cleaned_df[col] = cleaned_df[col].astype("Int64")
        elif dtype == "float":
            cleaned_df[col] = cleaned_df[col].astype(float)
        else:
            cleaned_df[col] = cleaned_df[col].astype(str)

    return analysis, llm_response, cleaned_df

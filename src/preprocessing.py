import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import ID_COLUMN, TARGET_COLUMN, CATEGORICAL_COLUMNS


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].fillna("unknown")
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    df = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)
    return df


def split_features_target(df: pd.DataFrame):
    session_ids = df[ID_COLUMN].copy() if ID_COLUMN in df.columns else None
    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")
    y = df[TARGET_COLUMN]
    return X, y, session_ids


def split_train_test(X, y, session_ids=None):
    if session_ids is not None:
        return train_test_split(
            X, y, session_ids, test_size=0.2, random_state=42
        )
    return train_test_split(X, y, test_size=0.2, random_state=42)
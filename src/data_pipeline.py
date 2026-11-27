"""Data loading, cleaning, leak-free splitting and the preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import DATA_PATH, FEATURES, PROCESSED_DIR, SEED, TARGET


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def clean_data(df):
    """Remove exact duplicate rows (1,081 in the raw data)."""
    df = df.drop_duplicates().reset_index(drop=True)
    df.index.name = "transaction_id"
    return df


def split_data(df, seed=SEED):
    """Stratified 70 / 15 / 15 split into train, validation and test sets.

    Stratification keeps the fraud rate (~0.17%) the same in every partition.
    The index (transaction_id) is kept so rows can be traced back.
    """
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def build_preprocessor():
    """Log-transform and scale Amount. V1-V28 are already PCA outputs and pass through.

    This object must be fitted on the training set only.
    """
    amount_steps = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        [("amount", amount_steps, ["Amount"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def save_splits(splits):
    """Save the splits as CSV files (used by the benchmark, drift and test scripts)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, (X, y) in splits.items():
        out = X.copy()
        out[TARGET] = y
        out.to_csv(PROCESSED_DIR / (name + ".csv"))


if __name__ == "__main__":
    data = clean_data(load_data())
    parts = split_data(data)
    save_splits(parts)
    for part_name, (X_part, y_part) in parts.items():
        print(part_name, X_part.shape, "fraud:", int(y_part.sum()))

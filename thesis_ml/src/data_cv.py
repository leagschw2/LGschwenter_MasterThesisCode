# Data loading for proper cross-validation
# src/data.py

import pandas as pd
from config_cv import (
    CV_FOLDERS,
    N_FOLDS,
    FOLD_TEMPLATE,
    METHOD_FILE_PREFIX,
    TARGET_COL,
)

# Given method and fold number, return train/val file paths
def get_fold_paths(method: str, fold_num: int):
    """
    Return (train_path, val_path) for a given method + fold.
    """
    method = method.lower()

    if method not in CV_FOLDERS:
        raise ValueError(f"Unknown method: {method}. Choose from {list(CV_FOLDERS.keys())}")

    if fold_num < 1 or fold_num > N_FOLDS:
        raise ValueError(f"fold_num must be 1-{N_FOLDS}")

    folder = CV_FOLDERS[method]
    prefix = METHOD_FILE_PREFIX[method]

    train_name = FOLD_TEMPLATE["train"].format(fold=fold_num, method=prefix)
    val_name = FOLD_TEMPLATE["val"].format(fold=fold_num)

    train_path = folder / train_name
    val_path = folder / val_name

    return train_path, val_path

# Load training and validation DataFrames for one fold
def load_cv_fold(method: str, fold_num: int):
    """
    Load training and validation DataFrames for one fold.
    Train is balanced, validation is unbalanced.
    """
    train_path, val_path = get_fold_paths(method, fold_num)

    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation file not found: {val_path}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # minimal sanity check
    if TARGET_COL not in train_df.columns:
        raise ValueError(f"{TARGET_COL} not found in train_df columns for {method}, fold {fold_num}")
    if TARGET_COL not in val_df.columns:
        raise ValueError(f"{TARGET_COL} not found in val_df columns for {method}, fold {fold_num}")

    return train_df, val_df

# Load all folds for a given method
def load_all_folds(method: str):
    """
    Load all folds as a list of (train_df, val_df).
    """
    folds = []
    for fold_num in range(1, N_FOLDS + 1):
        train_df, val_df = load_cv_fold(method, fold_num)
        folds.append((train_df, val_df))
    return folds

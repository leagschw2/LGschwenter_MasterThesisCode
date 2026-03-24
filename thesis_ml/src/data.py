# Data
# This file contains functions for loading CSV files and splitting data into features (X) and target (y)

import pandas as pd
from pathlib import Path


# Given a file path, load the CSV
def load_csv(file_path):
    """
    Load CSV file and return pandas DataFrame.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)
    return df

# train_files and data_dir from config.py, provides file names and path to files
def load_training_datasets(data_dir, train_files):
    """
    Load all training datasets (original, smote, adasyn, mwmote)

    Parameters
    ----------
    data_dir : Path
        Folder where the CSV files live
    train_files : dict
        Dictionary mapping names to filenames

    Returns
    -------
    datasets : dict
        Dictionary mapping dataset name -> DataFrame
    """
    datasets = {} # Empty dict to hold datasets

    for name, filename in train_files.items():
        file_path = data_dir / filename
        datasets[name] = load_csv(file_path)

    return datasets

# Split dataframe into features (X) and target (y)
def split_features_target(df, target_col, drop_cols=None):
    """
    Split a DataFrame into features X and target y.
    """
    if drop_cols is None:
        drop_cols = []

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    y = df[target_col]
    X = df.drop(columns=[target_col] + drop_cols, errors="ignore")

    return X, y



def print_class_balance(y):
    """
    Print the proportion of each class in the target.
    """
    print(y.value_counts(normalize=True)) # Can see balance of classes
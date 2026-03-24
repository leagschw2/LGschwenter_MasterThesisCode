# Data for final training/validation

import pandas as pd
from config_cv import FINAL_TRAIN_FILES, FINAL_TEST_FILE

def load_final_train_df(method):
    """
    Load the FULL balanced training dataframe for a given method.
    method: "unbalanced" | "smote" | "adasyn" | "mwmote"
    """
    if method not in FINAL_TRAIN_FILES:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(FINAL_TRAIN_FILES.keys())}")

    path = FINAL_TRAIN_FILES[method]
    if not path.exists():
        raise FileNotFoundError(f"Final training file not found: {path}")

    return pd.read_csv(path)


def load_final_test_df():
    """Load the final held-out test dataframe (merged val + test)."""
    if not FINAL_TEST_FILE.exists():
        raise FileNotFoundError(f"Test file not found: {FINAL_TEST_FILE}")
    return pd.read_csv(FINAL_TEST_FILE)

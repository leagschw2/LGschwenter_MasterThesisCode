# Preprocessing
# This file contains one-hot encoding & feature prep

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# StandardScaler: mean=0, std=1
# OneHotEncoder: convert categorical to binary columns
# ColumnTransformer: apply different transformations to different columns (ie. Scaling numeirical, one-hot encoding categorical)


def identify_column_types(X):
    """
    Split columns into categorical and numerical.

    Categorical = columns stored as text (object/category) or boolean (bool).
    Numerical   = everything else.
    """
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist() # Column names as list
    numerical_cols = [c for c in X.columns if c not in categorical_cols] # Not categorical, then numerical
    return categorical_cols, numerical_cols


def make_preprocessor(categorical_cols, numerical_cols):
    """
    Build a preprocessor that:
    - scales numerical columns (StandardScaler)
    - one-hot encodes categorical columns (OneHotEncoder)
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols), # handle_unknown="ignore": if new category in test set, produces zeros
        ],
        remainder="drop", # drop any columns not specified
    )
    return preprocessor

def get_catboost_cat_feature_indices(X, categorical_cols):
    """
    CatBoost needs indices (column positions) of categorical features.
    """
    return [X.columns.get_loc(col) for col in categorical_cols] # Find index of each categorical column

# --- TabPFN helpers (consistent categorical  into integers) ---
def fit_tabpfn_category_maps(X_df, cat_cols):
    """
    Fit category -> integer ID mappings on TRAINING data only.

    Returns:
      cat_maps: dict of dicts
        cat_maps[col][category_value] = integer_code

        cat_maps = {
                "lat": {"1": 0, "2": 1, "bilateral": 2},
                "topo": {"C18": 0, "C44": 1, "C50": 2}
                }
    """
    cat_maps = {} # Intialize Empty dictionary
    for c in cat_cols: # Loop one category at a time
        
        # Make sure we treat values consistently (string is safest)
        s = X_df[c].astype("string") # For categorial column c, convert to string type
        cats = pd.Series(s, dtype="category").cat.categories # Extract unique categories in column c
        cat_maps[c] = {cat: i for i, cat in enumerate(cats)} # Now map each category to an integer code
    return cat_maps


def make_tabpfn_matrix(X_df, cat_cols, num_cols, cat_maps=None, unknown_value=-1):
    """
    Create TabPFN input matrix.

    If cat_maps is provided:
      - categorical values are encoded using the TRAINING-fitted mapping
      - unseen categories become unknown_value (default -1)

    If cat_maps is None:
      - falls back to dataset-local encoding (OK for within-dataset CV,
        but NOT recommended for train/val/test comparisons)
    """
    X = X_df.copy()

    # Encode categoricals
    for c in cat_cols:
        if cat_maps is None:
            X[c] = X[c].astype("category").cat.codes # Creates new codes for each category in case cat_maps is None
        
        else:
            # consistent codes based on training mapping
            s = X[c].astype("string")
            X[c] = s.map(cat_maps[c]).fillna(unknown_value).astype(int)

    # Numeric columns -> float
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float) # Ensure numeric

    return X.to_numpy(dtype=float)

# Preprocessing

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config_cv import TARGET_COL, DROP_COLS, CAT_COLS, NUM_COLS


# ------------------------------------------------------------
# Basic utilities
# ------------------------------------------------------------

# Split dataframe into features (X) and target (y)
def split_features_target(df, target_col=TARGET_COL, drop_cols=DROP_COLS):
    """
    Returns X with EXACTLY NUM_COLS + CAT_COLS (fixed order), and y.
    Also enforces dtypes:
      - NUM_COLS -> numeric (float)
      - CAT_COLS -> string
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    y = df[target_col].astype(int)

    X = df.drop(columns=[target_col] + drop_cols, errors="ignore")

    wanted = NUM_COLS + CAT_COLS
    missing = [c for c in wanted if c not in X.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    X = X[wanted].copy()  # fixed order, exactly 21 cols

    # --- enforce numeric columns ---
    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    # If coercion created NaNs, raise a clear error
    bad = {c: int(X[c].isna().sum()) for c in NUM_COLS if X[c].isna().any()}
    if bad:
        raise ValueError(
            "Some NUM_COLS could not be converted to numeric (became NaN). "
            f"NaN counts: {bad}"
        )

    # --- enforce categorical columns ---
    for c in CAT_COLS:
        X[c] = X[c].astype("string")

    return X, y


# Print class balance
def print_class_balance(y, label=None):
    if label is not None:
        print(label)
    print(y.value_counts(normalize=True).sort_index())
    print()


# ------------------------------------------------------------
# One-hot + scaling (fit on train fold only) - Logistic, MLP, XGBoost
# ------------------------------------------------------------
# 

def fit_onehot_preprocessor(X_train, scale_numeric=True):
    """
    Fit on TRAIN fold only. Uses fixed column lists from config_cv.
    """
    transformers = []

    if scale_numeric:
        transformers.append(("num", StandardScaler(), NUM_COLS))
    else:
        transformers.append(("num", "passthrough", NUM_COLS))

    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    preprocessor.fit(X_train)
    return preprocessor


def transform_with_preprocessor(preprocessor, X):
    return preprocessor.transform(X)


# ------------------------------------------------------------
# TabPFN helpers (categoricals -> integers, fit map on train only)
# ------------------------------------------------------------

# 
def fit_tabpfn_category_maps(X_train_df):
    """
    Fit category->int maps on TRAIN fold only, using CAT_COLS.
    """
    cat_maps = {}
    for c in CAT_COLS:
        s = X_train_df[c].astype("string")
        cats = pd.Series(s, dtype="category").cat.categories
        cat_maps[c] = {cat: i for i, cat in enumerate(cats)}
    return cat_maps


def make_tabpfn_matrix(X_df, cat_maps, unknown_value=-1):
    """
    Convert X_df to numeric matrix:
      - numeric cols: float
      - cat cols: mapped int using cat_maps, unseen -> unknown_value
    """
    X = X_df.copy()

    # numeric
    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="raise").astype(float)

    # categorical
    for c in CAT_COLS:
        if c not in cat_maps:
            raise ValueError(f"Missing mapping for column '{c}'. Fit cat_maps on train fold first.")
        s = X[c].astype("string")
        X[c] = s.map(cat_maps[c]).fillna(unknown_value).astype(int)

    return X[NUM_COLS + CAT_COLS].to_numpy(dtype=float)



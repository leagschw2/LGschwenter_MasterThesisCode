import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config_cost import TARGET_COL, DROP_COLS, NUM_COLS, CAT_COLS, FEATURE_COLS


def split_features_target(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target col: {TARGET_COL}")

    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL] + DROP_COLS, errors="ignore")

    missing = [c for c in FEATURE_COLS if c not in X.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    X = X[FEATURE_COLS].copy()

    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)

    for c in CAT_COLS:
        X[c] = X[c].astype("string")

    return X, y


def fit_onehot_preprocessor(X_train: pd.DataFrame, scale_numeric: bool):
    transformers = []
    if scale_numeric:
        transformers.append(("num", StandardScaler(), NUM_COLS))
    else:
        transformers.append(("num", "passthrough", NUM_COLS))

    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS))

    preproc = ColumnTransformer(transformers=transformers, remainder="drop")
    preproc.fit(X_train)
    return preproc


def transform(preproc: ColumnTransformer, X: pd.DataFrame):
    return preproc.transform(X)

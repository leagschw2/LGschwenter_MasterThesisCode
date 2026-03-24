from pathlib import Path

# -------------------------
# Paths / files
# -------------------------
DESKTOP = Path.home() / "Desktop"

TRAIN_FILE = DESKTOP / "train_imputed_missForest.csv"
VAL_FILE   = DESKTOP / "val_imputed_missForest.csv"
TEST_FILE  = DESKTOP / "test_imputed_missForest.csv"

# -------------------------
# Columns / schema
# -------------------------
TARGET_COL = "outcome5"

DROP_COLS = ["patid", "tumid", "birth_year", "cant", "civ"]

NUM_COLS = ["index_age", "time_dx_to_tx", "pathsize", "er_pct", "pr_pct"]

CAT_COLS = [
    "lat", "topo", "m_detec", "cm", "y_ptnm", "pt", "pn", "grd", "sfu",
    "her2rec", "lymph", "ven", "stg_filled", "tt1", "tt2", "mph"
]

FEATURE_COLS = NUM_COLS + CAT_COLS

# -------------------------
# Repro / CV
# -------------------------
RANDOM_STATE = 42
N_FOLDS = 5

# -------------------------
# Cost-sensitive weighting
# -------------------------
# We define weights via sample-level weighting:
#   sample_weight_i = w  if y_i == 1 else 1
#
# Weighting schemes:
WEIGHT_METHODS = ["uniform", "isns", "inv_freq"]

# If you want to force fixed weights globally (based on full training set),
# set USE_FIXED_WEIGHTS=True and provide FIXED_W below.
# Otherwise, weights are computed per training fold (recommended).
USE_FIXED_WEIGHTS = False

FIXED_W = {
    "uniform": 1.0,
    # You can plug in your computed values if you set USE_FIXED_WEIGHTS=True:
    "isns": 7.082953,
    "inv_freq": 50.16822,
}

# -------------------------
# Hyperparameter grids
# -------------------------
LOGISTIC_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

XGB_PARAM_GRID = [
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "subsample": 0.9, "colsample_bytree": 0.9},
    {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 200, "subsample": 0.9, "colsample_bytree": 0.9},
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 400, "subsample": 0.9, "colsample_bytree": 0.9},
    {"max_depth": 4, "learning_rate": 0.10, "n_estimators": 250, "subsample": 0.9, "colsample_bytree": 0.9},
    {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 500, "subsample": 0.8, "colsample_bytree": 0.8},
]

CATBOOST_PARAM_GRID = [
    {"depth": 4, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3},
    {"depth": 4, "learning_rate": 0.10, "iterations": 300, "l2_leaf_reg": 3},
    {"depth": 6, "learning_rate": 0.05, "iterations": 700, "l2_leaf_reg": 3},
    {"depth": 6, "learning_rate": 0.10, "iterations": 400, "l2_leaf_reg": 3},
    {"depth": 6, "learning_rate": 0.05, "iterations": 700, "l2_leaf_reg": 10},
    {"depth": 8, "learning_rate": 0.05, "iterations": 900, "l2_leaf_reg": 10},
]

# CatBoost
# src/models/catboost_cv.py

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cv import TARGET_COL, DROP_COLS, N_FOLDS, CAT_COLS
from data_cv import load_cv_fold
from preprocessing_cv import split_features_target


def _prepare_catboost_dfs(X_train, X_val, cat_cols):
    """
    Ensure categorical columns are strings consistently for CatBoost.
    """
    X_train = X_train.copy()
    X_val = X_val.copy()

    for c in cat_cols:
        X_train[c] = X_train[c].astype("string")
        X_val[c] = X_val[c].astype("string")

    return X_train, X_val


def evaluate_catboost_on_saved_folds(method, params, random_state=42):
    """
    Evaluate CatBoost with a FIXED set of hyperparameters on saved folds.
    Returns:
      fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc
    """
    fold_pr = []
    fold_roc = []

    for fold_num in range(1, N_FOLDS + 1):
        train_df, val_df = load_cv_fold(method, fold_num)

        X_train, y_train = split_features_target(train_df, TARGET_COL, DROP_COLS)
        X_val, y_val = split_features_target(val_df, TARGET_COL, DROP_COLS)

        X_train_cb, X_val_cb = _prepare_catboost_dfs(X_train, X_val, CAT_COLS)

        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="PRAUC",
            random_seed=random_state,
            verbose=False,
            **params,
        )

        model.fit(X_train_cb, y_train, cat_features=CAT_COLS)

        y_val_proba = model.predict_proba(X_val_cb)[:, 1]

        pr_auc = average_precision_score(y_val, y_val_proba)
        roc_auc = roc_auc_score(y_val, y_val_proba)

        fold_pr.append(float(pr_auc))
        fold_roc.append(float(roc_auc))

    mean_pr = float(np.mean(fold_pr))
    std_pr = float(np.std(fold_pr))
    mean_roc = float(np.mean(fold_roc))
    std_roc = float(np.std(fold_roc))

    return fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc


def tune_catboost_on_saved_folds(method, param_grid=None, random_state=42):
    """
    Tune CatBoost using saved folds. Pick best by mean PR-AUC.
    Also records ROC-AUC (mean/std).
    """
    if param_grid is None:
        param_grid = [
            {"depth": 4, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3},
            {"depth": 4, "learning_rate": 0.10, "iterations": 300, "l2_leaf_reg": 3},
            {"depth": 6, "learning_rate": 0.05, "iterations": 700, "l2_leaf_reg": 3},
            {"depth": 6, "learning_rate": 0.10, "iterations": 400, "l2_leaf_reg": 3},
            {"depth": 6, "learning_rate": 0.05, "iterations": 700, "l2_leaf_reg": 10},
            {"depth": 8, "learning_rate": 0.05, "iterations": 900, "l2_leaf_reg": 10},
        ]

    mean_pr_list = []
    std_pr_list = []
    mean_roc_list = []
    std_roc_list = []
    details = []

    for params in param_grid:
        fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc = evaluate_catboost_on_saved_folds(
            method=method,
            params=params,
            random_state=random_state,
        )

        mean_pr_list.append(mean_pr)
        std_pr_list.append(std_pr)
        mean_roc_list.append(mean_roc)
        std_roc_list.append(std_roc)

        details.append({
            "params": params,
            "fold_pr_auc": fold_pr,
            "fold_roc_auc": fold_roc,
            "mean_pr_auc": mean_pr,
            "std_pr_auc": std_pr,
            "mean_roc_auc": mean_roc,
            "std_roc_auc": std_roc,
        })

    best_idx = int(np.argmax(mean_pr_list))
    best_params = param_grid[best_idx]

    results = {
        "param_grid": param_grid,
        "mean_pr_auc": mean_pr_list,
        "std_pr_auc": std_pr_list,
        "mean_roc_auc": mean_roc_list,
        "std_roc_auc": std_roc_list,
        "details": details,

        "best_params": best_params,
        "best_mean_pr_auc": mean_pr_list[best_idx],
        "best_std_pr_auc": std_pr_list[best_idx],
        "best_mean_roc_auc": mean_roc_list[best_idx],
        "best_std_roc_auc": std_roc_list[best_idx],
    }

    return best_params, results


def fit_catboost(X_df, y, best_params, random_state=42):
    """
    Fit final CatBoost model on full training data (not one-hot encoded).
    Uses CAT_COLS from config_cv.
    """
    X_df = X_df.copy()
    for c in CAT_COLS:
        X_df[c] = X_df[c].astype("string")

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=random_state,
        verbose=False,
        **best_params,
    )
    model.fit(X_df, y, cat_features=CAT_COLS)
    return model


# XGBoost
# src/models/xgboost_cv.py

import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cv import TARGET_COL, DROP_COLS, N_FOLDS
from data_cv import load_cv_fold
from preprocessing_cv import (
    split_features_target,
    fit_onehot_preprocessor,
    transform_with_preprocessor,
)


def evaluate_xgb_on_saved_folds(method, params, random_state=42):
    """
    Evaluate XGBoost with a FIXED set of hyperparameters on your saved folds.

    Returns:
      fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc
    """
    fold_pr = []
    fold_roc = []

    for fold_num in range(1, N_FOLDS + 1):
        train_df, val_df = load_cv_fold(method, fold_num)

        # Split X/y
        X_train_raw, y_train = split_features_target(train_df, TARGET_COL, DROP_COLS)
        X_val_raw, y_val = split_features_target(val_df, TARGET_COL, DROP_COLS)

        # Fit encoder on TRAIN fold only (no scaling needed for XGB)
        preproc = fit_onehot_preprocessor(X_train_raw, scale_numeric=False)
        X_train = transform_with_preprocessor(preproc, X_train_raw)
        X_val = transform_with_preprocessor(preproc, X_val_raw)

        # Model
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",       # PR-AUC during training
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
            **params,
        )

        model.fit(X_train, y_train)

        y_val_proba = model.predict_proba(X_val)[:, 1]

        pr_auc = average_precision_score(y_val, y_val_proba)
        roc_auc = roc_auc_score(y_val, y_val_proba)

        fold_pr.append(float(pr_auc))
        fold_roc.append(float(roc_auc))

    mean_pr = float(np.mean(fold_pr))
    std_pr = float(np.std(fold_pr))
    mean_roc = float(np.mean(fold_roc))
    std_roc = float(np.std(fold_roc))

    return fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc


def tune_xgb_on_saved_folds(method, param_grid=None, random_state=42):
    """
    Tune XGBoost using your saved folds (train balanced, val unbalanced).

    Pick best by mean PR-AUC.
    Also records ROC-AUC (mean/std).
    """
    if param_grid is None:
        param_grid = [
            {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 200, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 400, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 4, "learning_rate": 0.10, "n_estimators": 250, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 500, "subsample": 00.8, "colsample_bytree": 0.8},
        ]

    mean_pr_list = []
    std_pr_list = []
    mean_roc_list = []
    std_roc_list = []
    details = []

    for params in param_grid:
        fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc = evaluate_xgb_on_saved_folds(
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


def fit_xgb(X, y, best_params, random_state=42):
    """
    Fit final XGBoost model on full training data using best_params.
    Assumes X is already preprocessed (one-hot etc.).
    """
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",
        **best_params
    )
    model.fit(X, y)
    return model
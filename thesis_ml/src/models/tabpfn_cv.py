# TabPFN
# src/models/tabpfn.py

# TabPFN
# src/models/tabpfn_cv.py

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cv import TARGET_COL, DROP_COLS, N_FOLDS
from data_cv import load_cv_fold
from preprocessing_cv import (
    split_features_target,
    fit_tabpfn_category_maps,
    make_tabpfn_matrix,
)

try:
    from tabpfn import TabPFNClassifier
except Exception:
    TabPFNClassifier = None


def evaluate_tabpfn_on_saved_folds(method, random_state=42, device="cpu"):
    """
    Evaluate TabPFN on your saved folds (train balanced, val unbalanced).
    No hyperparameter tuning (TabPFN default config).

    Returns results dict with PR-AUC + ROC-AUC (fold + mean/std).
    """
    if TabPFNClassifier is None:
        raise ImportError("TabPFNClassifier could not be imported. Check your tabpfn installation.")

    fold_pr = []
    fold_roc = []

    for fold_num in range(1, N_FOLDS + 1):
        train_df, val_df = load_cv_fold(method, fold_num)

        # Split X/y (already enforces 21 cols + dtypes)
        X_train_df, y_train = split_features_target(train_df, TARGET_COL, DROP_COLS)
        X_val_df, y_val = split_features_target(val_df, TARGET_COL, DROP_COLS)

        # Fit category->int map on TRAIN fold only
        cat_maps = fit_tabpfn_category_maps(X_train_df)

        # Convert to numeric matrices
        X_train = make_tabpfn_matrix(X_train_df, cat_maps, unknown_value=-1)
        X_val = make_tabpfn_matrix(X_val_df, cat_maps, unknown_value=-1)

        model = TabPFNClassifier(
            device=device,
            ignore_pretraining_limits=True,
        )
        model.fit(X_train, y_train)

        y_val_proba = model.predict_proba(X_val)[:, 1]

        pr_auc = average_precision_score(y_val, y_val_proba)
        roc_auc = roc_auc_score(y_val, y_val_proba)

        fold_pr.append(float(pr_auc))
        fold_roc.append(float(roc_auc))

    results = {
        "fold_pr_auc": fold_pr,
        "mean_pr_auc": float(np.mean(fold_pr)),
        "std_pr_auc": float(np.std(fold_pr)),
        "fold_roc_auc": fold_roc,
        "mean_roc_auc": float(np.mean(fold_roc)),
        "std_roc_auc": float(np.std(fold_roc)),
    }

    return results


def fit_tabpfn(X_train_df, y_train, device="cpu"):
    """
    Fit TabPFN on a FULL training set (not one-hot).
    Returns (model, cat_maps) so you can transform val/test consistently.
    """
    if TabPFNClassifier is None:
        raise ImportError("TabPFNClassifier could not be imported. Check your tabpfn installation.")

    cat_maps = fit_tabpfn_category_maps(X_train_df)
    X_train = make_tabpfn_matrix(X_train_df, cat_maps, unknown_value=-1)

    model = TabPFNClassifier(device=device, ignore_pretraining_limits=True)
    model.fit(X_train, y_train)

    return model, cat_maps

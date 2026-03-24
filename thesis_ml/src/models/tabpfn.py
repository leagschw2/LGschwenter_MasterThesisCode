# TabPFN

# src/models/tabpfn.py

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

try:
    from tabpfn import TabPFNClassifier
except Exception as e:
    TabPFNClassifier = None


def tune_tabpfn_cv(X, y, cv_folds=3, random_state=42):
    """
    No Hyperparameter tuning for TabPFN
    We'll mainly evaluate CV PR-AUC for the default configuration.
    """
    if TabPFNClassifier is None: # Safety Check if TabPFN installed
        raise ImportError("TabPFNClassifier could not be imported. Check your tabpfn installation.")

    # Cross-Validation Setup
        # n_splits = cv_folds → split data into k folds
        # shuffle=True → randomly shuffle before splitting
        # StratifiedKFold → maintain class proportions
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    fold_scores = [] # one PR-AUC per fold.

    for train_idx, val_idx in skf.split(X, y):
        X_train = X[train_idx]
        X_val = X[val_idx]

        y_train = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]
        y_val = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

        model = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)  # keep CPU for simplicity
        model.fit(X_train, y_train)

        y_val_proba = model.predict_proba(X_val)[:, 1]
        ap = average_precision_score(y_val, y_val_proba)
        fold_scores.append(ap)

    results = {
        "mean_pr_auc": float(np.mean(fold_scores)),
        "std_pr_auc": float(np.std(fold_scores)),
        "fold_pr_auc": fold_scores,
    }
    return results


def fit_tabpfn(X, y):
    if TabPFNClassifier is None:
        raise ImportError("TabPFNClassifier could not be imported. Check your tabpfn installation.")

    model = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    model.fit(X, y)
    return model

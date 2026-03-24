# XGBoost

# Hyperparameters: max_depth (tree complexity), learning_rate (step size), n_estimators (number of trees), subsample, colsample_bytree

import numpy as np
from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

def tune_xgb_cv(X, y, cv_folds=5, random_state=42, param_grid=None):
    """
    Tune XGBoost using k-fold CV and PR-AUC (average precision).

    X can be numpy array or scipy sparse matrix (your one-hot output is often sparse).
    """

    # A simple, small default grid (you can expand later)
    if param_grid is None:
        param_grid = [ # Candidate hyperparameter combinations
            {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 200, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 400, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 4, "learning_rate": 0.10, "n_estimators": 250, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 500, "subsample": 0.8, "colsample_bytree": 0.8},
        ]

    # Cross-Validation Setup
        # n_splits = cv_folds → split data into k folds
        # shuffle=True → randomly shuffle before splitting
        # StratifiedKFold → maintain class proportions
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    mean_scores = [] # mean PR-AUC across folds for each param set
    std_scores = [] # std dev of PR-AUC across folds for each param set

    for params in param_grid:
        fold_scores = [] # Store PR-AUC from each fold

        for train_idx, val_idx in skf.split(X, y):
            X_train = X[train_idx]
            y_train = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]

            X_val = X[val_idx]
            y_val = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

            # MODEL: XGBoost
            model = XGBClassifier(
                objective="binary:logistic", # → binary classification, output probabilities
                eval_metric="aucpr",         # → use PR-AUC for evaluation during training
                random_state=random_state,
                n_jobs=-1, 
                tree_method="hist",          # For finding splits 
                **params
            )

            model.fit(X_train, y_train)

            y_val_proba = model.predict_proba(X_val)[:, 1]
            ap = average_precision_score(y_val, y_val_proba)
            fold_scores.append(ap)

        mean_scores.append(float(np.mean(fold_scores)))
        std_scores.append(float(np.std(fold_scores)))

    best_idx = int(np.argmax(mean_scores))
    best_params = param_grid[best_idx]

    results = {
        "param_grid": param_grid,
        "mean_pr_auc": mean_scores,
        "std_pr_auc": std_scores,
        "best_params": best_params,
        "best_mean_pr_auc": mean_scores[best_idx],
    }

    return best_params, results


def fit_xgb(X, y, best_params, random_state=42):
    """
    Fit final XGBoost model on full training data using best_params.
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
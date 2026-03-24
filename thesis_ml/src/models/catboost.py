# CatBoost

import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

def tune_catboost_cv(X_df, y, cat_cols, cv_folds=5, random_state=42, param_grid=None):
    """
    Tune CatBoost using k-fold CV and PR-AUC (average precision).

    Parameters
    ----------
    X_df : pandas DataFrame (NOT one-hot encoded)
    y : array-like (0/1)
    cat_cols : list of categorical column names
    """
    # Default Parameter Grid (If none provided)
    if param_grid is None:
        param_grid = [
            {"depth": 4, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3}, #  depth: tree depth, learning_rate: step size, iterations: number of trees
            {"depth": 4, "learning_rate": 0.10, "iterations": 300, "l2_leaf_reg": 3},
            {"depth": 6, "learning_rate": 0.05, "iterations": 700, "l2_leaf_reg": 3},
            {"depth": 6, "learning_rate": 0.10, "iterations": 400, "l2_leaf_reg": 3},
            {"depth": 6, "learning_rate": 0.05, "iterations": 700, "l2_leaf_reg": 10},
            {"depth": 8, "learning_rate": 0.05, "iterations": 900, "l2_leaf_reg": 10},
        ]

    # Cross-Validation Setup
        # n_splits = cv_folds → split data into k folds
        # shuffle=True → randomly shuffle before splitting
        # StratifiedKFold → maintain class proportions
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    mean_scores = [] # mean PR-AUC across folds for each param set
    std_scores = [] # std dev of PR-AUC across folds for each param set

    # For each parameter set
    for params in param_grid:
        fold_scores = []

        for train_idx, val_idx in skf.split(X_df, y):
            X_train = X_df.iloc[train_idx].copy()
            y_train = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]

            X_val = X_df.iloc[val_idx].copy()
            y_val = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

            model = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="PRAUC",      # PR-AUC
                random_seed=random_state,
                verbose=False,             
                **params
            )

            # Fit Model
            model.fit(X_train, y_train, cat_features=cat_cols)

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


def fit_catboost(X_df, y, cat_cols, best_params, random_state=42):
    """
    Fit final CatBoost model on full training data with best params.
    """
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=random_state,
        verbose=False,
        **best_params
    )
    model.fit(X_df, y, cat_features=cat_cols)
    return model
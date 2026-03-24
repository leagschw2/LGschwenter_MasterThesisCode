# MLP

# src/models/mlp.py

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier


def tune_mlp_cv(X, y, cv_folds=5, random_state=42, param_grid=None):
    """
    Tune an MLP using k-fold CV and PR-AUC (average precision).

    Assumes X is already preprocessed (scaled numeric + one-hot categoricals).
    """

    # Default Parameter Grid (If none provided)
    if param_grid is None:
        param_grid = [
            {"hidden_layer_sizes": (64,),  "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (128,), "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (64, 32),  "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (128, 64), "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (64,),  "alpha": 1e-3, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (128,), "alpha": 1e-3, "learning_rate_init": 1e-3},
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

        for train_idx, val_idx in skf.split(X, y):
            X_train = X[train_idx]
            X_val = X[val_idx]

            y_train = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]
            y_val = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

            model = MLPClassifier(
                activation="relu", # Activation Function
                solver="adam", # Optimization Algorithm
                max_iter=200, # Maximum Iterations
                early_stopping=True, # Stop if no improvement
                n_iter_no_change=10, # Stop after 10 no-improve iters
                random_state=random_state,
                **params
            )

            # Fit Model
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


def fit_mlp(X, y, best_params, random_state=42):
    """
    Fit final MLP model on full training data using best_params.
    """
    model = MLPClassifier(
        activation="relu",
        solver="adam",
        max_iter=200,
        early_stopping=False,   # final fit on all data
        random_state=random_state,
        **best_params
    )
    model.fit(X, y)
    return model

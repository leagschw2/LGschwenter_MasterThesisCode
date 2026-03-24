# Logistic Regression Model

# What this script does:
# 1. Try a few ridge strengths (C)
# 2. Do 5-fold CV on training set
# 3. Score each C using PR-AUC 
# 4. Pick best C
# 5. Train final model on full training set

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score


def tune_logistic_cv(X, y, cv_folds=5, random_state=42, C_grid=None):
    """
    Tune ridge-logistic regression (L2) using k-fold cross-validation
    and PR-AUC (average precision) as the metric.

    Parameters
    ----------
    X : array-like or sparse matrix
        Preprocessed feature matrix (scaled numeric + one-hot categorical).
    y : array-like
        Target labels (0/1).
    cv_folds : int
        Number of folds for StratifiedKFold.
    random_state : int
        Seed for reproducibility.
    C_grid : list or None
        Values of C to try. If None, uses a default grid.

    Returns
    -------
    best_C : float
        C value with highest mean CV PR-AUC.
    results : dict
        Contains grid and mean/std PR-AUC for each C.
    """
    if C_grid is None:
        C_grid = [0.01, 0.1, 1.0, 10.0, 100.0] # Controls strength of regularization
    
    # Cross-validation setup
        # n_splits = cv_folds → split data into k folds
        # shuffle=True → randomly shuffle before splitting
        # StratifiedKFold → maintain class proportions
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # Stored for each C
    mean_scores = [] # Mean PR-AUC across folds
    std_scores = [] # Standard deviation across folds

    for C in C_grid:
        fold_scores = [] # Store PR-AUC from each fold

        for train_idx, val_idx in skf.split(X, y): # skf.split(X, y) produces k splits 
            X_train_fold = X[train_idx] # Only rows corresponding to train_idx
            y_train_fold = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]

            X_val_fold = X[val_idx]
            y_val_fold = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

            # MODEL: Logistic Regression with L2 penalty (ridge)    
            model = LogisticRegression(
                penalty="l2",
                C=C,
                solver="lbfgs", # Optimization algorithm
                max_iter=5000,
            )

            # Estimates the logistic regression coefficients using this fold’s training data + chosen ridge strength C
            model.fit(X_train_fold, y_train_fold)

            # Predicted probabilities for the positive class (class 1)
            y_val_proba = model.predict_proba(X_val_fold)[:, 1]

            # PR-AUC = average precision score
            score = average_precision_score(y_val_fold, y_val_proba) # Calculate PR-AUC for this fold
            fold_scores.append(score)

        mean_scores.append(np.mean(fold_scores)) # average PR-AUC across folds
        std_scores.append(np.std(fold_scores)) # variability across folds

    best_idx = int(np.argmax(mean_scores)) # finds where mean PR-AUC is highest
    best_C = float(C_grid[best_idx])

    results = {
        "C_grid": C_grid,
        "mean_pr_auc": mean_scores,
        "std_pr_auc": std_scores,
        "best_C": best_C,
        "best_mean_pr_auc": mean_scores[best_idx],
    }

    return best_C, results


def fit_logistic(X, y, C):
    """
    Fit ridge-logistic regression on the full training data using chosen C.
    Returns the trained model.
    """
    model = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
    )
    model.fit(X, y)
    return model


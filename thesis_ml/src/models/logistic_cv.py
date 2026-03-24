
# Logistic Regression Model
# Evaluate each ridge strength C by looping over your 5 fold pairs
# For each C:
#   - Fit preprocessor on train fold only
#   - Transform train and val folds
#   - Fit logistic regression on balanced train fold
#   - Evaluate on unbalanced val fold (PR-AUC)
#   - Average PR-AUC over folds


import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cv import TARGET_COL, DROP_COLS, N_FOLDS
from data_cv import load_cv_fold
from preprocessing_cv import (
    split_features_target,
    fit_onehot_preprocessor,
    transform_with_preprocessor,
)


def tune_logistic_on_saved_folds(method, C_grid=None):
    if C_grid is None:
        C_grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    mean_scores = []
    std_scores = []
    all_fold_scores = {}

    mean_rocs = []
    std_rocs = []
    all_fold_rocs = {}
    

    for C in C_grid:
        fold_scores = []
        fold_rocs = []


        for fold_num in range(1, N_FOLDS + 1):
            train_df, val_df = load_cv_fold(method, fold_num)

            # split -> X has exactly NUM_COLS + CAT_COLS (21 columns)
            X_train_raw, y_train = split_features_target(train_df, TARGET_COL, DROP_COLS)
            X_val_raw, y_val = split_features_target(val_df, TARGET_COL, DROP_COLS)

            # fit preprocessing on TRAIN fold only
            preproc = fit_onehot_preprocessor(X_train_raw, scale_numeric=True)

            X_train = transform_with_preprocessor(preproc, X_train_raw)
            X_val = transform_with_preprocessor(preproc, X_val_raw)

            model = LogisticRegression(
                penalty="l2",
                C=C,
                solver="lbfgs",
                max_iter=5000,
            )
            model.fit(X_train, y_train)

            y_val_proba = model.predict_proba(X_val)[:, 1]

            pr_auc = average_precision_score(y_val, y_val_proba)
            roc_auc = roc_auc_score(y_val, y_val_proba)

            fold_scores.append(float(pr_auc))
            fold_rocs.append(float(roc_auc))

        mean_scores.append(float(np.mean(fold_scores)))
        std_scores.append(float(np.std(fold_scores)))
        all_fold_scores[float(C)] = fold_scores

        mean_rocs.append(float(np.mean(fold_rocs)))
        std_rocs.append(float(np.std(fold_rocs)))
        all_fold_rocs[float(C)] = fold_rocs

    best_idx = int(np.argmax(mean_scores))
    best_C = float(C_grid[best_idx])

    results = {
        "C_grid": [float(c) for c in C_grid],
        "mean_pr_auc": mean_scores,
        "std_pr_auc": std_scores,
        "fold_scores": all_fold_scores,
        "best_C": best_C,
        "best_mean_pr_auc": mean_scores[best_idx],
        "best_std_pr_auc": std_scores[best_idx],
        "mean_roc_auc": mean_rocs,
        "std_roc_auc": std_rocs,
        "best_mean_roc_auc": mean_rocs[best_idx],
        "best_std_roc_auc": std_rocs[best_idx],
        "fold_rocs": all_fold_rocs,
    }

    return best_C, results


def fit_logistic(X, y, C):
    model = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
    )
    model.fit(X, y)
    return model

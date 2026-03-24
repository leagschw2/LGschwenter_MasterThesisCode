import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cost import N_FOLDS, RANDOM_STATE, LOGISTIC_C_GRID, WEIGHT_METHODS
from preprocessing_cost import fit_onehot_preprocessor, transform
from models.common_cost import compute_w, make_sample_weight


def cv_logistic_cost(X_df, y, C: float, weight_method: str):
    """
    One CV run for a specific (C, weight_method).
    Logistic uses: one-hot + scaled numeric.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    pr_scores, roc_scores, w_used = [], [], []

    for tr_idx, va_idx in skf.split(X_df, y):
        X_tr_df, X_va_df = X_df.iloc[tr_idx], X_df.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        preproc = fit_onehot_preprocessor(X_tr_df, scale_numeric=True)
        X_tr = transform(preproc, X_tr_df)
        X_va = transform(preproc, X_va_df)

        w = compute_w(y_tr, weight_method)
        w_used.append(w)
        sw = make_sample_weight(y_tr, w)

        model = LogisticRegression(
            penalty="l2",
            C=float(C),
            solver="lbfgs",
            max_iter=5000,
        )
        model.fit(X_tr, y_tr, sample_weight=sw)

        yhat = model.predict_proba(X_va)[:, 1]
        pr_scores.append(average_precision_score(y_va, yhat))
        roc_scores.append(roc_auc_score(y_va, yhat))

    return {
        "mean_pr_auc": float(np.mean(pr_scores)),
        "std_pr_auc": float(np.std(pr_scores, ddof=1)) if len(pr_scores) > 1 else 0.0,
        "mean_roc_auc": float(np.mean(roc_scores)),
        "std_roc_auc": float(np.std(roc_scores, ddof=1)) if len(roc_scores) > 1 else 0.0,
        "fold_pr_auc": [float(x) for x in pr_scores],
        "fold_roc_auc": [float(x) for x in roc_scores],
        "w_per_fold": [float(x) for x in w_used],
    }


def tune_logistic_cost(X_df, y):
    """
    Grid search over:
      weight_method in WEIGHT_METHODS
      C in LOGISTIC_C_GRID
    Select by mean PR-AUC (ties can be broken by mean ROC-AUC).
    """
    best = None
    results = []

    for wm in WEIGHT_METHODS:
        for C in LOGISTIC_C_GRID:
            res = cv_logistic_cost(X_df, y, C=C, weight_method=wm)
            row = {"model": "logistic", "weight_method": wm, "C": float(C), **res}
            results.append(row)

            if best is None:
                best = row
            else:
                # primary: PR-AUC, secondary: ROC-AUC
                if (row["mean_pr_auc"] > best["mean_pr_auc"]) or (
                    row["mean_pr_auc"] == best["mean_pr_auc"] and row["mean_roc_auc"] > best["mean_roc_auc"]
                ):
                    best = row

    return best, results


def fit_logistic_final(X_train_df, y_train, C: float, weight_method: str):
    """
    Fit final logistic model on full training set (one-hot + scaled numeric),
    returning (model, preprocessor, w_used).
    """
    preproc = fit_onehot_preprocessor(X_train_df, scale_numeric=True)
    X_tr = transform(preproc, X_train_df)

    w = compute_w(y_train, weight_method)
    sw = make_sample_weight(y_train, w)

    model = LogisticRegression(
        penalty="l2",
        C=float(C),
        solver="lbfgs",
        max_iter=5000,
    )
    model.fit(X_tr, y_train, sample_weight=sw)
    return model, preproc, float(w)

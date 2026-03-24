import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cost import N_FOLDS, RANDOM_STATE, CAT_COLS, CATBOOST_PARAM_GRID, WEIGHT_METHODS
from models.common_cost import compute_w


def cv_catboost_cost(X_df, y, params: dict, weight_method: str):
    """
    One CV run for a specific (params, weight_method).
    CatBoost uses native categorical features (NO one-hot).
    Uses class_weights=[1, w].
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    pr_scores, roc_scores, w_used = [], [], []

    for tr_idx, va_idx in skf.split(X_df, y):
        X_tr = X_df.iloc[tr_idx].copy()
        X_va = X_df.iloc[va_idx].copy()
        y_tr = y.iloc[tr_idx]
        y_va = y.iloc[va_idx]

        for c in CAT_COLS:
            X_tr[c] = X_tr[c].astype("string")
            X_va[c] = X_va[c].astype("string")

        w = compute_w(y_tr, weight_method)
        w_used.append(w)

        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="PRAUC",
            random_seed=RANDOM_STATE,
            verbose=False,
            class_weights=[1.0, float(w)],
            **params,
        )
        model.fit(X_tr, y_tr, cat_features=CAT_COLS)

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


def tune_catboost_cost(X_df, y):
    """
    Grid search over:
      weight_method in WEIGHT_METHODS
      params in CATBOOST_PARAM_GRID
    Select by mean PR-AUC (tie-break ROC-AUC).
    """
    best = None
    results = []

    for wm in WEIGHT_METHODS:
        for params in CATBOOST_PARAM_GRID:
            res = cv_catboost_cost(X_df, y, params=params, weight_method=wm)
            row = {"model": "catboost", "weight_method": wm, "params": params, **res}
            results.append(row)

            if best is None:
                best = row
            else:
                if (row["mean_pr_auc"] > best["mean_pr_auc"]) or (
                    row["mean_pr_auc"] == best["mean_pr_auc"] and row["mean_roc_auc"] > best["mean_roc_auc"]
                ):
                    best = row

    return best, results


def fit_catboost_final(X_train_df, y_train, params: dict, weight_method: str):
    """
    Fit final CatBoost model on full training set (native cats),
    returning (model, w_used).
    """
    X_tr = X_train_df.copy()
    for c in CAT_COLS:
        X_tr[c] = X_tr[c].astype("string")

    w = compute_w(y_train, weight_method)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=RANDOM_STATE,
        verbose=False,
        class_weights=[1.0, float(w)],
        **params,
    )
    model.fit(X_tr, y_train, cat_features=CAT_COLS)
    return model, float(w)

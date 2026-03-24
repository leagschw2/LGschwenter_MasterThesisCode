import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

from config_cost import N_FOLDS, RANDOM_STATE, XGB_PARAM_GRID, WEIGHT_METHODS
from preprocessing_cost import fit_onehot_preprocessor, transform
from models.common_cost import compute_w, make_sample_weight


def cv_xgb_cost(X_df, y, params: dict, weight_method: str):
    """
    One CV run for a specific (params, weight_method).
    XGBoost uses: one-hot, NO scaling (trees don't need it).
    Uses sample_weight for unified meaning of w (avoid scale_pos_weight here).
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    pr_scores, roc_scores, w_used = [], [], []

    for tr_idx, va_idx in skf.split(X_df, y):
        X_tr_df, X_va_df = X_df.iloc[tr_idx], X_df.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        preproc = fit_onehot_preprocessor(X_tr_df, scale_numeric=False)
        X_tr = transform(preproc, X_tr_df)
        X_va = transform(preproc, X_va_df)

        w = compute_w(y_tr, weight_method)
        w_used.append(w)
        sw = make_sample_weight(y_tr, w)

        model = XGBClassifier(
            objective="binary:logistic",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="aucpr",
            **params,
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


def tune_xgb_cost(X_df, y):
    """
    Grid search over:
      weight_method in WEIGHT_METHODS
      params in XGB_PARAM_GRID
    Select by mean PR-AUC (tie-break ROC-AUC).
    """
    best = None
    results = []

    for wm in WEIGHT_METHODS:
        for params in XGB_PARAM_GRID:
            res = cv_xgb_cost(X_df, y, params=params, weight_method=wm)
            row = {"model": "xgboost", "weight_method": wm, "params": params, **res}
            results.append(row)

            if best is None:
                best = row
            else:
                if (row["mean_pr_auc"] > best["mean_pr_auc"]) or (
                    row["mean_pr_auc"] == best["mean_pr_auc"] and row["mean_roc_auc"] > best["mean_roc_auc"]
                ):
                    best = row

    return best, results


def fit_xgb_final(X_train_df, y_train, params: dict, weight_method: str):
    """
    Fit final XGB model on full training set (one-hot, no scaling),
    returning (model, preprocessor, w_used).
    """
    preproc = fit_onehot_preprocessor(X_train_df, scale_numeric=False)
    X_tr = transform(preproc, X_train_df)

    w = compute_w(y_train, weight_method)
    sw = make_sample_weight(y_train, w)

    model = XGBClassifier(
        objective="binary:logistic",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="aucpr",
        **params,
    )
    model.fit(X_tr, y_train, sample_weight=sw)
    return model, preproc, float(w)

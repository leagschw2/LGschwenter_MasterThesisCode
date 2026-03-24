# MLP Cost-Sensitive Model
# src_cost/models/mlp_cost.py

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import optuna

from config_cost import RANDOM_STATE
from preprocessing_cost import fit_onehot_preprocessor, transform, split_features_target
from models.common_cost import compute_w, make_sample_weight


def tune_mlp_cost(X_train, y_train, weight_methods=None, n_trials=50):
    """
    Tune MLP using Optuna across different weight methods.
    Uses on-the-fly StratifiedKFold (not pre-saved folds).
    
    Returns best config overall and all trial results.
    """
    from sklearn.model_selection import StratifiedKFold
    
    if weight_methods is None:
        weight_methods = ["uniform", "isns", "inv_freq"]
    
    all_results = []
    best_overall = None
    
    for wm in weight_methods:
        print(f"Tuning MLP with weight_method={wm} using Optuna ({n_trials} trials)...")
        
        def objective(trial):
            """Optuna objective function to maximize mean PR-AUC across folds"""
            
            # Define hyperparameter search space
            hidden_layer_sizes_option = trial.suggest_categorical(
                "hidden_layer_sizes_option", 
                ["(64,)", "(128,)", "(256,)", "(64,32)", "(128,64)", "(256,128)", "(128,64,32)"]
            )
            hidden_layer_sizes = eval(hidden_layer_sizes_option)
            
            alpha = trial.suggest_float("alpha", 1e-5, 1e-2, log=True)
            learning_rate_init = trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)
            
            params = {
                "hidden_layer_sizes": hidden_layer_sizes,
                "alpha": alpha,
                "learning_rate_init": learning_rate_init,
            }
            
            # Evaluate on 5-fold CV
            pr_scores = []
            roc_scores = []
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            
            for train_idx, val_idx in skf.split(X_train, y_train):
                X_tr = X_train.iloc[train_idx]
                y_tr = y_train.iloc[train_idx]
                X_val = X_train.iloc[val_idx]
                y_val = y_train.iloc[val_idx]
                
                # Preprocess
                preproc = fit_onehot_preprocessor(X_tr, scale_numeric=True)
                X_tr_p = transform(preproc, X_tr)
                X_val_p = transform(preproc, X_val)
                
                # Compute weight and sample weight
                w = compute_w(y_tr, wm)
                sw = make_sample_weight(y_tr, w)
                
                # Train MLP
                model = MLPClassifier(
                    activation="relu",
                    solver="adam",
                    max_iter=200,
                    early_stopping=True,
                    n_iter_no_change=10,
                    random_state=RANDOM_STATE,
                    **params,
                )
                model.fit(X_tr_p, y_tr, sample_weight=sw)
                
                # Evaluate
                yhat = model.predict_proba(X_val_p)[:, 1]
                pr_scores.append(average_precision_score(y_val, yhat))
                roc_scores.append(roc_auc_score(y_val, yhat))
            
            # Return mean PR-AUC to maximize
            mean_pr = float(np.mean(pr_scores))
            
            # Store additional metrics
            trial.set_user_attr("mean_roc_auc", float(np.mean(roc_scores)))
            trial.set_user_attr("std_pr_auc", float(np.std(pr_scores, ddof=1)))
            trial.set_user_attr("std_roc_auc", float(np.std(roc_scores, ddof=1)))
            trial.set_user_attr("fold_pr_auc", pr_scores)
            trial.set_user_attr("fold_roc_auc", roc_scores)
            
            return mean_pr
        
        # Create and run Optuna study
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        
        # Store all trials for this weight method
        for trial in study.trials:
            if trial.value is not None:
                trial_params = {
                    "hidden_layer_sizes": eval(trial.params["hidden_layer_sizes_option"]),
                    "alpha": trial.params["alpha"],
                    "learning_rate_init": trial.params["learning_rate_init"],
                }
                all_results.append({
                    "model": "mlp",
                    "weight_method": wm,
                    "params": trial_params,
                    "mean_pr_auc": trial.value,
                    "std_pr_auc": trial.user_attrs.get("std_pr_auc", 0.0),
                    "mean_roc_auc": trial.user_attrs.get("mean_roc_auc", 0.0),
                    "std_roc_auc": trial.user_attrs.get("std_roc_auc", 0.0),
                    "fold_pr_auc": trial.user_attrs.get("fold_pr_auc", []),
                    "fold_roc_auc": trial.user_attrs.get("fold_roc_auc", []),
                })
        
        # Track best overall
        best_trial = study.best_trial
        best_config = {
            "model": "mlp",
            "weight_method": wm,
            "params": {
                "hidden_layer_sizes": eval(best_trial.params["hidden_layer_sizes_option"]),
                "alpha": best_trial.params["alpha"],
                "learning_rate_init": best_trial.params["learning_rate_init"],
            },
            "mean_pr_auc": best_trial.value,
            "std_pr_auc": best_trial.user_attrs.get("std_pr_auc", 0.0),
            "mean_roc_auc": best_trial.user_attrs.get("mean_roc_auc", 0.0),
            "std_roc_auc": best_trial.user_attrs.get("std_roc_auc", 0.0),
            "fold_pr_auc": best_trial.user_attrs.get("fold_pr_auc", []),
            "fold_roc_auc": best_trial.user_attrs.get("fold_roc_auc", []),
        }
        
        if best_overall is None or best_config["mean_pr_auc"] > best_overall["mean_pr_auc"]:
            best_overall = best_config
        
        print(f"  Best PR-AUC: {best_config['mean_pr_auc']:.4f} ± {best_config['std_pr_auc']:.4f}")
    
    return best_overall, all_results


def fit_mlp_final(X_train, y_train, params, weight_method):
    """
    Fit final MLP model on full training data using best params.
    
    Returns:
        model: Fitted MLPClassifier
        preproc: Fitted preprocessor
        w_used: Weight value used
    """
    # Preprocess
    preproc = fit_onehot_preprocessor(X_train, scale_numeric=True)
    X_train_p = transform(preproc, X_train)
    
    # Compute weight
    w = compute_w(y_train, weight_method)
    sw = make_sample_weight(y_train, w)
    
    # Train final model
    model = MLPClassifier(
        activation="relu",
        solver="adam",
        max_iter=200,
        early_stopping=False,  # No early stopping for final model
        random_state=RANDOM_STATE,
        **params,
    )
    model.fit(X_train_p, y_train, sample_weight=sw)
    
    return model, preproc, w

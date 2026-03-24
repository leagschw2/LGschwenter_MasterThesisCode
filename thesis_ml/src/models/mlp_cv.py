
# MLP Model
# src/models/mlp_cv.py

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import optuna

from config_cv import TARGET_COL, DROP_COLS, N_FOLDS
from data_cv import load_cv_fold
from preprocessing_cv import (
    split_features_target,
    fit_onehot_preprocessor,
    transform_with_preprocessor,
)


def evaluate_mlp_on_saved_folds(method, params, random_state=42):
    """
    Evaluate an MLP with a FIXED set of hyperparameters on your saved folds.

    Returns:
      fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc
    """
    fold_pr = []
    fold_roc = []

    for fold_num in range(1, N_FOLDS + 1):
        train_df, val_df = load_cv_fold(method, fold_num)

        # Split X/y
        X_train_raw, y_train = split_features_target(train_df, TARGET_COL, DROP_COLS)
        X_val_raw, y_val = split_features_target(val_df, TARGET_COL, DROP_COLS)

        # Fit preprocessing on TRAIN fold only (MLP needs scaling)
        preproc = fit_onehot_preprocessor(X_train_raw, scale_numeric=True)
        X_train = transform_with_preprocessor(preproc, X_train_raw)
        X_val = transform_with_preprocessor(preproc, X_val_raw)

        model = MLPClassifier(
            activation="relu",
            solver="adam",
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=random_state,
            **params,
        )

        model.fit(X_train, y_train)

        y_val_proba = model.predict_proba(X_val)[:, 1]

        pr_auc = average_precision_score(y_val, y_val_proba)
        roc_auc = roc_auc_score(y_val, y_val_proba)

        fold_pr.append(float(pr_auc))
        fold_roc.append(float(roc_auc))

    mean_pr = float(np.mean(fold_pr))
    std_pr = float(np.std(fold_pr))
    mean_roc = float(np.mean(fold_roc))
    std_roc = float(np.std(fold_roc))

    return fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc


def tune_mlp_on_saved_folds(method, param_grid=None, random_state=42):
    """
    Tune MLP using your saved folds (train balanced, val unbalanced).

    Pick best by mean PR-AUC.
    Also records ROC-AUC (mean/std).
    """
    if param_grid is None:
        param_grid = [
            {"hidden_layer_sizes": (64,),      "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (128,),     "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (64, 32),   "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (128, 64),  "alpha": 1e-4, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (64,),      "alpha": 1e-3, "learning_rate_init": 1e-3},
            {"hidden_layer_sizes": (128,),     "alpha": 1e-3, "learning_rate_init": 1e-3},
        ]

    mean_pr_list = []
    std_pr_list = []
    mean_roc_list = []
    std_roc_list = []
    details = []

    for params in param_grid:
        fold_pr, fold_roc, mean_pr, std_pr, mean_roc, std_roc = evaluate_mlp_on_saved_folds(
            method=method,
            params=params,
            random_state=random_state,
        )

        mean_pr_list.append(mean_pr)
        std_pr_list.append(std_pr)
        mean_roc_list.append(mean_roc)
        std_roc_list.append(std_roc)

        details.append({
            "params": params,
            "fold_pr_auc": fold_pr,
            "fold_roc_auc": fold_roc,
            "mean_pr_auc": mean_pr,
            "std_pr_auc": std_pr,
            "mean_roc_auc": mean_roc,
            "std_roc_auc": std_roc,
        })

    best_idx = int(np.argmax(mean_pr_list))
    best_params = param_grid[best_idx]

    results = {
        "param_grid": param_grid,
        "mean_pr_auc": mean_pr_list,
        "std_pr_auc": std_pr_list,
        "mean_roc_auc": mean_roc_list,
        "std_roc_auc": std_roc_list,
        "details": details,

        "best_params": best_params,
        "best_mean_pr_auc": mean_pr_list[best_idx],
        "best_std_pr_auc": std_pr_list[best_idx],
        "best_mean_roc_auc": mean_roc_list[best_idx],
        "best_std_roc_auc": std_roc_list[best_idx],
    }

    return best_params, results


def fit_mlp(X, y, best_params, random_state=42):
    """
    Fit final MLP model on full training data using best_params.
    Assumes X is already preprocessed (scaled numeric + one-hot categoricals).
    """
    model = MLPClassifier(
        activation="relu",
        solver="adam",
        max_iter=200,
        early_stopping=False,   # final fit on all data
        random_state=random_state,
        **best_params,
    )
    model.fit(X, y)
    return model


def tune_mlp_with_optuna(method, n_trials=50, random_state=42):
    """
    Tune MLP using Optuna to find optimal hyperparameters.
    
    Args:
        method: Balancing method (e.g., "smote", "adasyn", "mwmote")
        n_trials: Number of Optuna trials to run
        random_state: Random seed for reproducibility
    
    Returns:
        best_params: Dictionary of best hyperparameters
        results: Dictionary containing trial history and best performance
    """
    
    def objective(trial):
        """Optuna objective function to maximize mean PR-AUC across folds"""
        
        # Define hyperparameter search space
        hidden_layer_sizes_option = trial.suggest_categorical(
            "hidden_layer_sizes_option", 
            ["(64,)", "(128,)", "(256,)", "(64,32)", "(128,64)", "(256,128)", "(128,64,32)"]
        )
        
        # Convert string to tuple
        hidden_layer_sizes = eval(hidden_layer_sizes_option)
        
        alpha = trial.suggest_float("alpha", 1e-5, 1e-2, log=True)
        learning_rate_init = trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)
        
        params = {
            "hidden_layer_sizes": hidden_layer_sizes,
            "alpha": alpha,
            "learning_rate_init": learning_rate_init,
        }
        
        # Evaluate on all folds
        fold_pr = []
        fold_roc = []
        
        for fold_num in range(1, N_FOLDS + 1):
            train_df, val_df = load_cv_fold(method, fold_num)
            
            # Split X/y
            X_train_raw, y_train = split_features_target(train_df, TARGET_COL, DROP_COLS)
            X_val_raw, y_val = split_features_target(val_df, TARGET_COL, DROP_COLS)
            
            # Fit preprocessing on TRAIN fold only
            preproc = fit_onehot_preprocessor(X_train_raw, scale_numeric=True)
            X_train = transform_with_preprocessor(preproc, X_train_raw)
            X_val = transform_with_preprocessor(preproc, X_val_raw)
            
            model = MLPClassifier(
                activation="relu",
                solver="adam",
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=random_state,
                **params,
            )
            
            model.fit(X_train, y_train)
            y_val_proba = model.predict_proba(X_val)[:, 1]
            
            pr_auc = average_precision_score(y_val, y_val_proba)
            roc_auc = roc_auc_score(y_val, y_val_proba)
            
            fold_pr.append(float(pr_auc))
            fold_roc.append(float(roc_auc))
        
        # Return mean PR-AUC to maximize
        mean_pr = float(np.mean(fold_pr))
        
        # Store additional metrics in trial user attributes
        trial.set_user_attr("mean_roc_auc", float(np.mean(fold_roc)))
        trial.set_user_attr("std_pr_auc", float(np.std(fold_pr)))
        trial.set_user_attr("std_roc_auc", float(np.std(fold_roc)))
        trial.set_user_attr("fold_pr_auc", fold_pr)
        trial.set_user_attr("fold_roc_auc", fold_roc)
        
        return mean_pr
    
    # Create and run Optuna study
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # Reduce output noise
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Extract best trial information
    best_trial = study.best_trial
    best_params = {
        "hidden_layer_sizes": eval(best_trial.params["hidden_layer_sizes_option"]),
        "alpha": best_trial.params["alpha"],
        "learning_rate_init": best_trial.params["learning_rate_init"],
    }
    
    # Create detailed results in same format as original function
    details = []
    for trial in study.trials:
        trial_params = {
            "hidden_layer_sizes": eval(trial.params["hidden_layer_sizes_option"]),
            "alpha": trial.params["alpha"],
            "learning_rate_init": trial.params["learning_rate_init"],
        }
        details.append({
            "params": trial_params,
            "fold_pr_auc": trial.user_attrs.get("fold_pr_auc", []),
            "fold_roc_auc": trial.user_attrs.get("fold_roc_auc", []),
            "mean_pr_auc": trial.value if trial.value is not None else 0.0,
            "std_pr_auc": trial.user_attrs.get("std_pr_auc", 0.0),
            "mean_roc_auc": trial.user_attrs.get("mean_roc_auc", 0.0),
            "std_roc_auc": trial.user_attrs.get("std_roc_auc", 0.0),
        })
    
    # Extract param_grid (all unique parameter combinations tested)
    param_grid = [d["params"] for d in details]
    mean_pr_list = [d["mean_pr_auc"] for d in details]
    std_pr_list = [d["std_pr_auc"] for d in details]
    mean_roc_list = [d["mean_roc_auc"] for d in details]
    std_roc_list = [d["std_roc_auc"] for d in details]
    
    results = {
        "param_grid": param_grid,
        "mean_pr_auc": mean_pr_list,
        "std_pr_auc": std_pr_list,
        "mean_roc_auc": mean_roc_list,
        "std_roc_auc": std_roc_list,
        "details": details,
        
        "best_params": best_params,
        "best_mean_pr_auc": best_trial.value,
        "best_std_pr_auc": best_trial.user_attrs.get("std_pr_auc", 0.0),
        "best_mean_roc_auc": best_trial.user_attrs.get("mean_roc_auc", 0.0),
        "best_std_roc_auc": best_trial.user_attrs.get("std_roc_auc", 0.0),
        
        # Additional Optuna-specific info
        "optuna_study": study,
        "n_trials": len(study.trials),
    }
    
    return best_params, results


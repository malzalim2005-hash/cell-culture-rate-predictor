"""Hyperparameter selection, outer cross-validation, sensitivity, polynomial baseline."""
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterSampler, train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import make_scorer
from .config import SEARCH_SPACE, SEED, TARGETS
from .data import metric_rows, metrics
from .models import fit_evaluate


def save_csv(rows, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)


def serialize_params(params):
    return dict(params, hidden_layers=list(params["hidden_layers"]))


def pick_best(x, y, tables, settings, smoke=False):
    """Randomized 80/20 validation, explicitly not the final generalization estimate."""
    xtr, xva, ytr, yva = train_test_split(x, y, test_size=0.2, random_state=SEED)
    trials = list(ParameterSampler(SEARCH_SPACE, n_iter=settings.search_trials, random_state=SEED))
    rows = []
    for i, params in enumerate(trials, 1):
        start = time.perf_counter()
        result = fit_evaluate(xtr, ytr, xva, yva, params, settings.search_epochs, SEED + i)
        rows.append({"trial": i, **{k: str(v) if k == "hidden_layers" else v for k, v in params.items()},
                     "mean_nrmse": float(result.nrmse.mean()),
                     **{f"nrmse_{j+1}": float(z) for j, z in enumerate(result.nrmse)},
                     "seconds": round(time.perf_counter() - start, 2)})
        if settings.verbose:
            print(f"  Search {i:02d}/{len(trials)} | NRMSE={result.nrmse.mean():.4f}")
    save_csv(rows, tables / "hyperparameter_search.csv")
    idx = int(np.argmin([r["mean_nrmse"] for r in rows]))
    best = serialize_params(trials[idx])
    with (tables / "optimal_hyperparameters.json").open("w") as fh:
        json.dump({"optimal_hyperparameters": best, "selection_mean_nrmse": rows[idx]["mean_nrmse"],
                   "search_trials": len(trials), "search_epochs": settings.search_epochs,
                   "full_grid_size": math.prod(len(v) for v in SEARCH_SPACE.values())}, fh, indent=2)
    return best, rows


def crossvalidate_optimal(x, y, best, tables, settings):
    cv = KFold(n_splits=settings.optimal_folds, shuffle=True, random_state=SEED)
    rows, history_rows, prediction_rows, fold_info = [], [], [], []
    for fold, (it, iv) in enumerate(cv.split(x), 1):
        print(f"  Optimal network: fold {fold}/{settings.optimal_folds}")
        start = time.perf_counter()
        result = fit_evaluate(x[it], y[it], x[iv], y[iv], best, settings.training_epochs,
                              SEED + fold, adaptive=True,
                              max_epochs=settings.max_training_epochs,
                              increment=settings.additional_epochs)
        elapsed = time.perf_counter() - start
        rows.extend(metric_rows(y[iv], result.y_pred, fold=fold, model="neural_network"))
        history_rows.extend(dict(fold=fold, **v) for v in result.history)
        fold_info.append(dict(fold=fold, trained_epochs=result.trained_epochs,
                              plateau_heuristic=result.converged, seconds=elapsed))
        for row_idx, (truth, pred) in enumerate(zip(y[iv], result.y_pred)):
            prediction_rows.extend(dict(fold=fold, row_id=int(iv[row_idx]), target=target,
                                        actual=float(actual), predicted=float(predicted))
                                   for target, actual, predicted in zip(TARGETS, truth, pred))
    save_csv(rows, tables / "optimal_cv_metrics.csv")
    save_csv(history_rows, tables / "optimal_loss_history.csv")
    save_csv(prediction_rows, tables / "optimal_cv_predictions.csv")
    save_csv(fold_info, tables / "optimal_convergence.csv")
    return rows, history_rows, prediction_rows, fold_info


def sensitivity_values(best):
    hidden = tuple(best["hidden_layers"])
    # Two demonstrably smaller and two larger networks by width and parameter count.
    architecture = [tuple(max(2, round(w * factor)) for w in hidden)
                    for factor in (0.25, 0.5, 1., 2., 4.)]
    batch = int(best["batch_size"])
    lr = float(best["learning_rate"])
    wd = float(best["weight_decay"])
    decays = [0., 1e-6, 1e-5, 1e-4, 1e-3] if wd == 0 else [wd/100, wd/10, wd, wd*10, wd*100]
    return {
        "hidden_layers": architecture,
        "activation": ["sigmoid", "tanh", "relu", "leakyrelu"],
        "learning_rate": [lr/4, lr/2, lr, lr*2, lr*4],
        "batch_size": [max(2, batch//4), max(2, batch//2), batch, batch*2, batch*4],
        "weight_decay": decays,
    }


def sensitivity(x, y, best, tables, settings):
    cv = list(KFold(n_splits=settings.sensitivity_folds, shuffle=True, random_state=SEED).split(x))
    values = sensitivity_values(best)
    all_rows = []
    for name, choices in values.items():
        rows = []
        for j, value in enumerate(choices):
            params = dict(best, **{name: value})
            for fold, (it, iv) in enumerate(cv, 1):
                result = fit_evaluate(x[it], y[it], x[iv], y[iv], params, settings.training_epochs,
                                      SEED + fold)
                rows.extend(metric_rows(y[iv], result.y_pred, hyperparameter=name,
                                        value=str(value), variant_index=j,
                                        is_optimal=(tuple(value) == tuple(best[name]) if name == "hidden_layers"
                                                    else value == best[name]), fold=fold))
            print(f"  Sensitivity {name}: {j+1}/{len(choices)}")
        save_csv(rows, tables / f"sensitivity_{name}.csv")
        all_rows.extend(rows)
    # Aggregate the three targets within each fold BEFORE measuring fold-to-fold
    # standard deviation. Otherwise the error bars mix target differences with CV variation.
    all_df = pd.DataFrame(all_rows)
    fold_means = (all_df.groupby(['hyperparameter', 'variant_index', 'value', 'fold'],
                                 as_index=False).agg(nrmse=('nrmse', 'mean')))
    overall = (fold_means.groupby(['hyperparameter', 'variant_index', 'value'], as_index=False)
               .agg(nrmse_mean=('nrmse', 'mean'), nrmse_sd=('nrmse', 'std')))
    per_target = (all_df.groupby(['hyperparameter', 'variant_index', 'value', 'target'],
                                 as_index=False)
                  .agg(nrmse_mean=('nrmse', 'mean'), nrmse_sd=('nrmse', 'std'),
                       rmse_mean=('rmse', 'mean'), rmse_sd=('rmse', 'std')))
    overall.to_csv(tables / 'sensitivity_summary.csv', index=False)
    per_target.to_csv(tables / 'sensitivity_target_summary.csv', index=False)
    return all_rows


def score_nrmse(y_true, y_pred):
    try:
        return float(np.mean(metrics(y_true, y_pred)[1]))
    except ValueError:
        return 1e12


def polynomial_baseline(x, y, tables, settings):
    """Nested tuning inside each outer training fold; no test leakage."""
    cv = KFold(n_splits=settings.optimal_folds, shuffle=True, random_state=SEED)
    rows, selection = [], []
    for fold, (it, iv) in enumerate(cv.split(x), 1):
        start = time.perf_counter()
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(include_bias=False)),
            ("ridge", Ridge()),
        ])
        regressor = TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
        grid = {
            "regressor__poly__degree": [1, 2, 3],
            "regressor__ridge__alpha": [0.01, 0.1, 1, 10],
        }
        search = GridSearchCV(regressor, grid, cv=settings.polynomial_inner_folds,
                              scoring=make_scorer(score_nrmse, greater_is_better=False),
                              n_jobs=1, refit=True)
        search.fit(x[it], y[it])
        pred = search.predict(x[iv])
        rows.extend(metric_rows(y[iv], pred, fold=fold, model="polynomial_regression"))
        selection.append(dict(fold=fold, degree=search.best_params_["regressor__poly__degree"],
                              alpha=search.best_params_["regressor__ridge__alpha"],
                              seconds=time.perf_counter() - start))
        print(f"  Polynomial model: fold {fold}/{settings.optimal_folds}")
    save_csv(rows, tables / "polynomial_cv_metrics.csv")
    save_csv(selection, tables / "polynomial_tuning.csv")
    return rows, selection

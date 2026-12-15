"""Model registry, pipelines, participant-wise CV, hyper-parameter search, metrics and export."""
from __future__ import annotations
import json, platform, subprocess, sys, time, warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib, numpy as np, pandas as pd
import sklearn
from scipy.stats import pearsonr, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

# MODELS
def _lgbm(seed, **kw):
    from lightgbm import LGBMRegressor
    p = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, random_state=seed, verbose=-1)
    return LGBMRegressor(**{**p, **kw})


AVAILABLE = ["ridge", "rf", "lgbm", "mlp", "huber", "lad", "lgbm_mae", "lgbm_huber"]


def make_estimator(name: str, seed: int = SEED):
    """Losses: ridge/rf/lgbm/mlp = squared error (optimise RMSE).
    huber, lgbm_huber = squared near 0, linear for big errors.
    lad (L1-penalised least absolute deviation), lgbm_mae = absolute error (optimise MAE)."""
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return Ridge(alpha=100.0)
    if name == "huber":
        from sklearn.linear_model import HuberRegressor
        return HuberRegressor(epsilon=1.35, alpha=100.0, max_iter=500)
    if name == "lad":
        from sklearn.linear_model import QuantileRegressor
        return QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.3, n_jobs=1, random_state=seed)
    if name == "lgbm":
        return _lgbm(seed)
    if name == "lgbm_mae":
        return _lgbm(seed, objective="l1")
    if name == "lgbm_huber":
        return _lgbm(seed, objective="huber", alpha=2.0)
    if name == "mlp":
        return MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-2, early_stopping=True,
                            n_iter_no_change=15, max_iter=500, random_state=seed)
    raise ValueError(f"unknown model {name!r}; choose from {AVAILABLE}")


NATIVE_NAN_MODELS = {"lgbm", "lgbm_mae", "lgbm_huber", "rf"}


def build_pipeline(name: str, seed: int = SEED, indicator: bool = False, native_nan: bool = False) -> Pipeline:
    """Default: impute -> scale -> model.
    native_nan=True (tree models only): no imputer/scaler - the model sees NaN and learns what to do with missing values.
    Fit on a DataFrame so `feature_names_in_` is the feature list either way."""
    if native_nan:
        if name not in NATIVE_NAN_MODELS:
            raise ValueError(f"{name!r} cannot handle NaN natively; use one of {sorted(NATIVE_NAN_MODELS)}")
        return Pipeline([("model", make_estimator(name, seed))])
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True,
                                 add_indicator=indicator)),   # indicator=True: also learn from "value was missing/invalid"
        ("scale", StandardScaler()),
        ("model", make_estimator(name, seed)),
    ])


PARAM_GRIDS = {
    "ridge": {"model__alpha": list(np.logspace(-2, 4, 13))},
    "rf": {"model__max_depth": [None, 8, 16], "model__min_samples_leaf": [3, 5, 10, 20],
           "model__max_features": [0.1, 0.2, 0.5, 0.75, "sqrt"]},
    "lgbm": {"model__n_estimators": [200, 300, 400, 500, 750],
             "model__learning_rate": [0.005, 0.01, 0.02, 0.05, 0.1], "model__num_leaves": [7, 15, 31],
             "model__min_child_samples": [10, 20, 50]},
    "mlp": {"model__hidden_layer_sizes": [(64,), (128, 64), (256, 128), (256, 128, 64), (256, 128, 128, 64)],
            "model__alpha": [1e-3, 1e-2, 1e-1], "model__learning_rate_init": [1e-3, 3e-4]},
}


PARAM_GRIDS["huber"] = {"model__alpha": list(np.logspace(0, 4, 9)), "model__epsilon": [1.1, 1.35, 2.0]}
PARAM_GRIDS["lad"] = {"model__alpha": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]}
PARAM_GRIDS["lgbm_mae"] = dict(PARAM_GRIDS["lgbm"])
PARAM_GRIDS["lgbm_huber"] = {**PARAM_GRIDS["lgbm"], "model__alpha": [1.0, 2.0, 3.0]}


# METRICS
def regression_report(y, p, groups) -> dict:
    """Pooled metrics + within-subject correlation."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float), "g": np.asarray(groups)})
    err = d.p - d.y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        within = [pearsonr(g.y, g.p)[0] for _, g in d.groupby("g") if len(g) >= 5 and g.y.std() > 0 and g.p.std() > 0]
        within = [w for w in within if np.isfinite(w)]
    return dict(
        rmse=float(np.sqrt((err ** 2).mean())), mae=float(err.abs().mean()),
        r2=float(1 - (err ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()),
        pearson=float(pearsonr(d.y, d.p)[0]) if d.p.std() > 0 else np.nan,
        spearman=float(spearmanr(d.y, d.p)[0]) if d.p.std() > 0 else np.nan,
        within_subj_r=float(np.mean(within)) if within else np.nan,
        within_subj_r_median=float(np.median(within)) if within else np.nan,
        pred_std=float(d.p.std()), y_std=float(d.y.std()),
        calib_slope=float(np.cov(d.y, d.p)[0, 1] / d.p.var()) if d.p.var() > 0 else np.nan,
        n_subjects=int(d.g.nunique()), n_trials=len(d))


def compare_models(names, X, y, groups, n_splits=5, n_jobs=-1, **pipe_kw):
    """Subject-wise CV (GroupKFold) for several models -> (table, out-of-fold predictions)."""
    rows, oof = [], {}
    for n in names:
        t = time.time()
        oof[n] = cross_val_predict(build_pipeline(n, **pipe_kw), X, y, groups=groups,
                                   cv=GroupKFold(n_splits), n_jobs=n_jobs)
        rows.append({"model": n, **regression_report(y, oof[n], groups), "sec": round(time.time() - t, 1)})
    return pd.DataFrame(rows).set_index("model"), oof


# SEARCH
def _searcher(name, grid, cv, n_iter, scoring, n_jobs, seed):
    pipe = build_pipeline(name, seed=seed)
    grid = grid or PARAM_GRIDS[name]
    if n_iter:
        return RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=n_jobs,
                                  random_state=seed, refit=True, verbose=1)
    return GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=n_jobs, refit=True, verbose=1)


def grid_search(name, X, y, groups, grid=None, n_splits=5, n_iter=None,
                scoring="neg_root_mean_squared_error", n_jobs=-1, seed=SEED):
    """Subject-wise grid (or randomized, if n_iter) search. Returns the fitted searcher."""
    gs = _searcher(name, grid, GroupKFold(n_splits), n_iter, scoring, n_jobs, seed)
    gs.fit(X, y, groups=groups)
    return gs


def nested_cv(name, X, y, groups, grid=None, outer=5, inner=3, n_iter=None, seed=SEED, scoring="neg_root_mean_squared_error"):
    """Nested CV estimate of 'tune + fit': the search never sees the outer test participants."""
    oof = np.zeros(len(y))
    X = X.reset_index(drop=True); y = np.asarray(y); groups = np.asarray(groups)
    for tr, te in GroupKFold(outer).split(X, y, groups):
        gs = _searcher(name, grid, GroupKFold(inner), n_iter, scoring, -1, seed)
        gs.fit(X.iloc[tr], y[tr], groups=groups[tr])
        oof[te] = gs.predict(X.iloc[te])
    return oof


# EXPORT
def export_model(pipe: Pipeline, path, metrics: dict | None = None, extra: dict | None = None, verify: bool = True):
    """Save the fitted pipeline (.joblib) + JSON sidecar. With verify=True the file is re-loaded in a clean
    interpreter to prove it is self-contained."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    feats = list(pipe.feature_names_in_)
    joblib.dump(pipe, path, compress=3)
    if verify:
        code = ("import joblib,sys; m=joblib.load(sys.argv[1]); print(len(m.feature_names_in_))")
        r = subprocess.run([sys.executable, "-I", "-c", code, str(path)], capture_output=True, text=True)
        if r.returncode or r.stdout.strip() != str(len(feats)):
            raise RuntimeError(f"exported model is not loadable standalone:\n{r.stderr}")
    meta = dict(
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        feature_cols=feats, metrics=metrics or {},
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
        usage="pipe = joblib.load(path); pred = pipe.predict(df[list(pipe.feature_names_in_)])  # NRS on the 0..out_max scale",
        **(extra or {}))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    return path


def group_ablation(name, df, pool, base_groups, y, groups, n_splits=5, **pipe_kw) -> pd.DataFrame:
    """Which feature groups help? CV for: base set, base minus each enabled group, base plus each disabled group.
    `pool` = candidate columns of all groups. Same folds for every variant."""
    from .features import assign_group
    by_g = {}
    for c in pool:
        by_g.setdefault(assign_group(c), []).append(c)
    base = [c for g in base_groups for c in by_g.get(g, [])]
    rows = []

    def run(label, cols):
        p = cross_val_predict(build_pipeline(name, **pipe_kw), df[cols], y, groups=groups, cv=GroupKFold(n_splits), n_jobs=-1)
        rows.append({"variant": label, "n_features": len(cols), **regression_report(y, p, groups)})

    run("base", base)
    for g, cols in by_g.items():
        if g in base_groups:
            run(f"- {g}", [c for c in base if c not in set(cols)])
        else:
            run(f"+ {g}", base + cols)
    return pd.DataFrame(rows).set_index("variant")


def compare_feature_sets(names, sets: dict, y, groups, n_splits=5, n_jobs=-1, **pipe_kw) -> pd.DataFrame:
    """Same subject-wise folds for several feature sets x models, e.g. stimulus-only vs EEG vs EEG+stimulus."""
    rows = []
    for label, Xs in sets.items():
        for n in names:
            p = cross_val_predict(build_pipeline(n, **pipe_kw), Xs, y, groups=groups, cv=GroupKFold(n_splits), n_jobs=n_jobs)
            rows.append({"features": label, "model": n, "n_features": Xs.shape[1], **regression_report(y, p, groups)})
    return pd.DataFrame(rows).set_index(["features", "model"])
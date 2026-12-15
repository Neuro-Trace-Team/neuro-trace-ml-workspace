"""Command-line training: cross-validation, optional search, final fit and export.

  python -m src.train --model lgbm                       # CV + final fit + export
  python -m src.train --model lgbm --search --n-iter 40  # tune first
  python -m src.train --model ridge --search --nested    # nested CV estimate of tuning
  python -m src.train --model all --no-export            # just compare
  python -m src.train --model rf --rebuild               # rebuild cached dataset after preprocessing changed
"""
from datetime import date
import argparse, json
from sklearn.model_selection import GroupKFold, cross_val_predict
from . import config as C
from .data import build_dataset
from .features import apply_qc, check_feature_list, get_candidate_cols, load_feature_file
from .modeling import AVAILABLE, build_pipeline, compare_models, export_model, grid_search, nested_cv, regression_report

MODELS = ["ridge", "rf", "lgbm", "mlp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm", choices=AVAILABLE + ["all"])
    ap.add_argument("--tasks", nargs="*", help="restrict to these tasks")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--scoring", default="neg_root_mean_squared_error", choices=["neg_root_mean_squared_error", "neg_mean_absolute_error"],
                    help="metric used by the hyper-parameter search")
    ap.add_argument("--n-iter", type=int, default=None, help="randomized search with N samples instead of full grid")
    ap.add_argument("--nested", action="store_true", help="nested CV estimate for the search (slow)")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--features", default=str(getattr(C, "FEATURES_FILE", "features/default.txt")), help="curated feature list")
    a = ap.parse_args()

    df = apply_qc(build_dataset(force=a.rebuild), getattr(C, "QC_RULES", []))
    if a.tasks:
        df = df[df.task.isin(a.tasks)].reset_index(drop=True)
    cols = load_feature_file(a.features)
    pool = get_candidate_cols(df, getattr(C, "FEATURE_REGEX", None), getattr(C, "EXTRA_EXCLUDE", ()), getattr(C, "FEATURE_GROUPS_ON", None))
    check_feature_list(df, cols, pool)
    X, y, g = df[cols], df["y"].values, df["subj"].values
    print(f"{len(df)} trials | {df.subj.nunique()} subjects | {len(cols)} features from {a.features}")

    models_dir = getattr(C, "MODELS", C.REPORTS.parent / "models")
    reports = C.REPORTS; reports.mkdir(exist_ok=True)

    if a.model == "all":
        tab, _ = compare_models(["dummy"] + MODELS, X, y, g, a.splits)
        print(tab.round(3)); tab.to_csv(reports / "model_comparison.csv"); return

    pipe = build_pipeline(a.model)
    note = "subject-wise CV, default hyper-parameters"
    if a.search:
        gs = grid_search(a.model, X, y, g, n_splits=a.splits, n_iter=a.n_iter, scoring=a.scoring)
        print("best params:", gs.best_params_, f"| cv {a.scoring[4:]}:", round(-gs.best_score_, 4))
        pipe = build_pipeline(a.model).set_params(**gs.best_params_)
        note = "subject-wise CV, params selected on the same folds (optimistic)"
        if a.nested:
            oof = nested_cv(a.model, X, y, g, n_iter=a.n_iter, outer=a.splits, scoring=a.scoring)
            note = "nested subject-wise CV"
    if not (a.search and a.nested):
        oof = cross_val_predict(pipe, X, y, groups=g, cv=GroupKFold(a.splits), n_jobs=-1)
    metrics = regression_report(y, oof, g)
    print(note, json.dumps({k: round(v, 3) for k, v in metrics.items()}, indent=1))

    pipe.fit(X, y)          # final model uses all subjects
    if not a.no_export:
        version = date.today().isoformat()
        name = f"{a.model}_{C.PREPROC_VERSION}_{version}"
        p = export_model(pipe, models_dir / f"{name}.joblib", {**metrics, "cv_note": note},
                         dict(model=a.model, features_file=a.features, out_max=C.OUT_MAX, rating_scale=C.RATING_SCALE,
                              preproc_version=C.PREPROC_VERSION, target_version=version,
                              tasks=sorted(df.task.unique()), n_trials=len(df), n_subjects=int(df.subj.nunique()),
                              best_params=gs.best_params_ if a.search else None))
        print("saved", p)


if __name__ == "__main__":
    main()
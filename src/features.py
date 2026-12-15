"""Feature groups, trial quality control and unsupervised feature selection.

The code only proposes a feature list from a redundancy report that never uses the target.
The proposal is reviewed manually and has to be saved as features/default.txt - training reads that list.

    python -m src.features suggest [--threshold 0.95] [--out features/candidate.txt]
    (output has to be reviewed, then saved as features/default.txt; a leading '#' disables a feature)
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

# Never model inputs: labels, identifiers, trial order/time (leakage or subject memorisation).
NON_FEATURES = {
    "y", "Painrating", "ID", "subj", "task", "experiment", "session", "run",
    "Trial_Num", "pos", "event_index", "event_time_s", "pain_rating", "pain_rating_status", 
    "pain_rating_source_csv_row", "source_csv_row", "source_event_index",
}
ALWAYS_KEEP_ON_LOAD = {"event_index", "event_time_s"}   # Needed by the loader to join trials with ratings

# Feature groups, by column name (first match wins). Columns that match no group are not features (IDs, timestamps, reasons, fit diagnostics, window boundaries, strings), so a new column never silently becomes a model input.
_BANDS = r"(?:delta|theta|alpha|beta|gamma|high_gamma|spectral)"
_SPEC = rf"(?:permutation_entropy|paf|paf_hz|paf_prominence|absolute_{_BANDS}_power|gamma_power|relative_(?:delta|theta|alpha|beta)_power|theta_alpha_ratio)"
_CHG = r"_.*(?:_power_(?:relative_change|db_change)_(?:mean_channels|global)|permutation_entropy_change|paf_change)$"
FEATURE_GROUPS = {
    "lep": r"^lep_(?:peak_)?(?:n1|n2_cz|p2_cz|n2_p2_cz)_(?:amplitude_uv|latency_ms)$",
    "lep_gaussian": r"^lep_gaussian_(?:n1|n2_cz|p2_cz|n2_p2_cz)_(?:amplitude_uv|latency_ms)$",
    "lep_reconstruction": r"^lep_reconstruction_(?:n1|n2_cz|p2_cz|n2_p2_cz)_(?:amplitude_uv|latency_ms)$",
    "lep_baseline": r"^lep_.*baseline_(?:mean|noise)_uv$",
    "tfr": r"^tfr_.*_db$",
    "highgamma": r"high_gamma_power_db_change|^db_change_absolute_high_gamma_power$|^absolute_high_gamma_power$",
    "baseline_spectral": rf"^baseline_{_SPEC}$",
    "early_spectral": rf"^early_{_SPEC}$",
    "sustained_spectral": rf"^sustained_{_SPEC}$",
    "early_change": rf"^early{_CHG}",
    "sustained_change": rf"^sustained{_CHG}",
    "alias_early": (r"^(?:permutation_entropy|paf_hz|paf_prominence|paf_quality|(?:absolute|relative)_\w+_power|gamma_power|"
                    r"theta_alpha_ratio|(?:relative_change|db_change)_\w+)$"),
    "microstate": r"^microstate_\d+_(?:duration|coverage|occurrence)$",
    "graph": r"^(?:delta|theta|alpha|beta|gamma)_(?:global_efficiency|local_efficiency|characteristic_path_length)$",
    # Quality-control columns: never features, used to FILTER trials (see apply_qc / qc_summary)
    "qc": (r"(?:^|_)valid$|baseline_available$|^overlap_flag$|overlaps_next_event$|out_of_bounds$|max_peak_to_peak_uv$|"
           r"sample_count$|^cluster_size$|baseline_trimmed$|contaminated$|interpolated$|verified$|reference_changed$|channel_masks_equal$"),
}
_RX = {g: re.compile(p) for g, p in FEATURE_GROUPS.items()}
DEFAULT_GROUPS_ON = ["lep", "tfr", "highgamma", "baseline_spectral", "early_spectral", "sustained_spectral",
                     "early_change", "sustained_change"]       # off: lep_baseline, alias_early (aliases), microstate, graph


def assign_group(name: str) -> str | None:
    for g, rx in _RX.items():
        if rx.search(name):
            return g
    return None


def keep_on_load(name: str) -> bool:
    """Used as `usecols=` when reading combined_features.csv: drops reasons/strings/timestamps/IDs."""
    return name in ALWAYS_KEEP_ON_LOAD or assign_group(name) is not None


_FLAG_MAP = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0, "yes": 1.0, "no": 0.0}


def _to_flag(s: pd.Series, name: str = "") -> pd.Series:
    """Any dtype (bool, int, float, object, str, string[pyarrow], mixed bool/NaN) -> float32 with 1/0/NaN.
    Unexpected values become NaN with a warning."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype("float32")
    txt = s.astype("string").str.strip().str.lower()
    txt = txt.mask(txt.isin(["", "nan", "none", "<na>"]))
    out = pd.to_numeric(txt.map(_FLAG_MAP), errors="coerce")
    bad = txt.notna() & out.isna()
    if bad.any():
        import warnings
        warnings.warn(f"QC column {name!r}: {int(bad.sum())} non-boolean values set to NaN, e.g. {txt[bad].unique()[:5].tolist()}"
                      "; check whether it belongs in FEATURE_GROUPS['qc']")
    return out.astype("float32")


def coerce_qc_flags(df: pd.DataFrame) -> pd.DataFrame:
    """True/False/NaN-like QC columns (any dtype) -> float32 1.0/0.0/NaN so they can be easily cached and compared with `==`."""
    for c in df.columns:
        if assign_group(c) == "qc" and df[c].dtype != "float32":
            df[c] = _to_flag(df[c], c)
    return df


def inventory_header(csv_path, groups_on=None) -> pd.DataFrame:
    """Read only the header of one features file: which columns fall into which group, and which are unassigned."""
    names = pd.read_csv(csv_path, nrows=0).columns
    on = set(DEFAULT_GROUPS_ON if groups_on is None else groups_on)
    inv = pd.DataFrame({"column": names, "group": [assign_group(c) or "UNASSIGNED" for c in names]})
    inv["used_by_default"] = inv.group.isin(on)
    return inv


def get_candidate_cols(df: pd.DataFrame, regex: str | None = None, extra_exclude=(), groups=None) -> list[str]:
    """Numeric columns belonging to an enabled feature group (default DEFAULT_GROUPS_ON)."""
    on = set(DEFAULT_GROUPS_ON if groups is None else groups)
    cols = [c for c in df.columns if c not in NON_FEATURES and c not in set(extra_exclude) and assign_group(c) in on
            and pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]
    if regex:
        cols = [c for c in cols if re.search(regex, c)]
    return [c for c in cols if df[c].notna().any()]


def audit_columns(df: pd.DataFrame, used: list[str]) -> pd.DataFrame:
    """Numeric columns not in `used` (QC flags excluded) with their Pearson correlation with y, sorted by |r|."""
    rest = [c for c in df.select_dtypes("number").columns if c not in used and assign_group(c) != "qc"]
    return pd.DataFrame({"group": [assign_group(c) or "-" for c in rest], "n_unique": df[rest].nunique(),
                         "corr_with_y": df[rest].corrwith(df["y"])}).sort_values("corr_with_y", key=abs, ascending=False)


# Trial-level quality control
def qc_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Share of trials with flag==1 for every binary QC column, per task (is this window valid / overlapping / ...?)."""
    cols = [c for c in df.columns if assign_group(c) == "qc" and set(df[c].dropna().unique()) <= {0.0, 1.0} and df[c].notna().any()]
    return df.groupby("task")[cols].mean().T.round(3)


def apply_qc(df: pd.DataFrame, rules) -> pd.DataFrame:
    """rules = [(column, required_value), ...] e.g. [("early_window_valid", 1), ("overlap_flag", 0)]. NaN counts as failing. A deployed model has to apply the same rules before predicting."""
    out = df
    for col, val in rules:
        ok = out[col] == val
        print(f"QC {col}=={val}: keeping {ok.sum()}/{len(out)} ({ok.mean():.1%})")
        out = out[ok]
    return out.reset_index(drop=True)


def redundancy_report(df: pd.DataFrame, cols: list[str], threshold: float = 0.95, method: str = "spearman") -> pd.DataFrame:
    """Cluster features by |corr| (average linkage on 1-|r|; features in a group are on average >= threshold correlated).
    Suggests one representative per group: least missing, then most 'central'. Constant features are never kept."""
    X = df[cols]
    c = X.corr(method=method).abs().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(c, 1.0)
    lab = fcluster(linkage(squareform(np.clip(1 - c, 0, None), checks=False), "average"),
                   t=1 - threshold, criterion="distance")
    miss, const = X.isna().mean().values, (X.nunique() <= 1).values
    rows = []
    for g in np.unique(lab):
        idx = np.where(lab == g)[0]
        central = c[np.ix_(idx, idx)].mean(axis=1)
        order = sorted(range(len(idx)), key=lambda k: (const[idx[k]], miss[idx[k]], -central[k]))
        rep = idx[order[0]]
        for i in idx:
            rows.append(dict(feature=cols[i], group=int(g), group_size=len(idx), missing_frac=round(float(miss[i]), 4),
                             constant=bool(const[i]), suggested_keep=bool(i == rep and not const[i]),
                             r_to_kept=round(float(c[i, rep]), 3)))
    return pd.DataFrame(rows).sort_values(["group", "suggested_keep"], ascending=[True, False]).reset_index(drop=True)


def write_feature_file(report: pd.DataFrame, path, threshold: float) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    out = [f"# Candidate features (redundancy threshold |r|>={threshold}, target not used).",
           "# One feature per line; '# name' = disabled. Reviewed manually and saved as default.txt.", ""]
    for g, grp in report.groupby("group", sort=True):
        kept = grp[grp.suggested_keep]
        out.append(f"# redundancy group {g}: {len(grp)} feature(s)" if len(grp) > 1 else f"# redundancy group {g}: single")
        for r in grp.itertuples():
            tag = assign_group(r.feature) or "?"
            if r.suggested_keep:
                out.append(f"{r.feature}   # {tag}" + (f", missing={r.missing_frac:.1%}" if r.missing_frac else ""))
            else:
                why = "constant" if r.constant else f"r={r.r_to_kept} with {kept.feature.iloc[0]}"
                out.append(f"# {r.feature}   # {tag}, dropped: {why}")
        out.append("")
    path.write_text("\n".join(out))
    return path


def load_feature_file(path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.features suggest`, review the output and save it as {path}.")
    cols = [ln.split("#", 1)[0].strip() for ln in path.read_text().splitlines()]
    cols = [c for c in cols if c]
    if len(cols) != len(set(cols)):
        raise ValueError(f"duplicate features in {path}")
    return cols


def check_feature_list(df: pd.DataFrame, feats: list[str], pool: list[str] | None = None) -> None:
    """Fail on features that no longer exist; report new columns that are not in the list - perhaps preprocessing changed?"""
    banned = [c for c in feats if c in NON_FEATURES]
    if banned:
        raise ValueError(f"features in the list are in NON_FEATURES (labels/ids/trial order) - remove them from the feature file: {banned}")
    gone = [c for c in feats if c not in df.columns]
    if gone:
        raise KeyError(f"{len(gone)} features from the list are missing in the data (preprocessing changed?): {gone[:10]}")
    new = [c for c in (pool or []) if c not in feats]
    print(f"feature list: {len(feats)} used | {len(new)} other candidate columns not used")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["suggest"])
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--out", default="features/candidate.txt")
    a = ap.parse_args()
    from . import config as C
    from .data import build_dataset
    df = build_dataset()
    pool = get_candidate_cols(df, getattr(C, "FEATURE_REGEX", None), getattr(C, "EXTRA_EXCLUDE", ()), getattr(C, "FEATURE_GROUPS_ON", None))
    rep = redundancy_report(df, pool, a.threshold)
    p = write_feature_file(rep, a.out, a.threshold)
    print(f"{len(pool)} candidates -> {int(rep.suggested_keep.sum())} suggested | review {p}")


if __name__ == "__main__":
    main()

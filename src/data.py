"""Index recordings, load features, join labels, build the modelling frame (cached)."""
from datetime import date
import re
import numpy as np, pandas as pd

from src.features import coerce_qc_flags, keep_on_load
from . import config as C

REC_RE = re.compile(r"^(?:ses-(?P<ses>\d+)_)?task-(?P<task>\w+?)_run-(?P<run>\d+)$")

ALIGNMENT_FEATURES = ("lep_peak_n2_p2_cz_amplitude_uv", "relative_change_absolute_gamma_power")

def load_participants() -> dict[str, pd.DataFrame]:
    out = {}
    for f in C.SUPP.glob("participants_singletrial_*.csv"):
        task = f.stem.replace("participants_singletrial_", "").strip()
        lab = pd.read_csv(f)
        lab.columns = lab.columns.str.strip()
        out[task] = lab
    return out

def index_recordings() -> pd.DataFrame:
    rows = []
    for f in C.PROC.rglob("combined_features.csv"):
        rec = f.parent
        m = REC_RE.match(rec.name)
        if not m:
            print("Unparsed:", rec); continue
        rows.append(dict(path=f, experiment=f.parents[2].name, ID=int(rec.parent.name.split("-")[1]),
                         session=int(m["ses"]) if m["ses"] else 1, task=m["task"], run=int(m["run"])))
    return pd.DataFrame(rows).sort_values(["task", "ID", "session", "run"]).reset_index(drop=True)

def load_features(index: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for r in index.itertuples():
        df = pd.read_csv(r.path, usecols=keep_on_load, low_memory=False)
        df = coerce_qc_flags(df)
        fc = df.select_dtypes("float64").columns
        df[fc] = df[fc].astype("float32")
        parts.append(df.assign(task=r.task, ID=r.ID, session=r.session, run=r.run, experiment=r.experiment))
    return pd.concat(parts, ignore_index=True)

def clean_events(f: pd.DataFrame, task: str) -> pd.DataFrame:
    f = f.sort_values(["ID", "session", "run", "event_time_s"], kind="stable")
    if task in C.MAX_EVENT_INDEX:
        f = f[f["event_index"] < C.MAX_EVENT_INDEX[task]]
    else:
        f = f[f["event_time_s"] > 0]
    if task in C.KEEP_LAST:
        f = f.groupby(["ID", "session", "run"]).tail(C.KEEP_LAST[task])
    return f

def number_trials(f: pd.DataFrame, tps: int | None) -> pd.DataFrame:
    f = f.copy()
    f["pos"] = f.groupby(["ID", "session", "run"]).cumcount() + 1
    f["Trial_Num"] = (f["session"] - 1) * tps + f["pos"] if tps else f.groupby("ID").cumcount() + 1
    return f

def join_task(feats: pd.DataFrame, lab: pd.DataFrame, task: str) -> pd.DataFrame:
    f = number_trials(clean_events(feats[feats["task"] == task], task), C.TPS.get(task))
    m = f.merge(lab, on=["ID", "Trial_Num"], how="outer", validate="one_to_one", indicator=True)
    m["task"] = task
    return m

def alignment_check(df: pd.DataFrame, feat="relative_change_absolute_gamma_power") -> pd.DataFrame:
    """Regression test for the join: correlation at shift 0 must beat shifts -1/+1 in every task."""
    rows = {}
    for t, m in df.groupby("task"):
        m = m.sort_values(["ID", "Trial_Num"])
        z = lambda col: m.groupby("ID")[col].transform(lambda s: (s - s.mean()) / s.std())
        x, yy = z(feat), z("Painrating")
        rows[t] = {k: x.corr(yy.groupby(m["ID"]).shift(k)) for k in (-1, 0, 1)}
    out = pd.DataFrame(rows).T
    out["ok"] = out[0] > out[[-1, 1]].max(axis=1)
    return out

def alignment_report(df: pd.DataFrame) -> pd.DataFrame:
    """Run alignment_check for every feature in ALIGNMENT_FEATURES."""
    return pd.concat({f: alignment_check(df, f) for f in ALIGNMENT_FEATURES}, names=["feature", "task"])

def build_dataset(force: bool = False) -> pd.DataFrame:
    C.CACHE.mkdir(exist_ok=True); C.REPORTS.mkdir(exist_ok=True)
    version = date.today().isoformat()
    cache = C.CACHE / f"dataset_{C.PREPROC_VERSION}_{version}.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)

    idx = index_recordings()
    feats = load_features(idx[idx.task.isin(C.JOINABLE)])
    labs = load_participants()
    merged = pd.concat([join_task(feats, labs[t], t) for t in C.JOINABLE], ignore_index=True)

    rep = merged.groupby(["task", "_merge"], observed=True).size().unstack(fill_value=0)
    rep.to_csv(C.REPORTS / "join_report.csv"); print(rep)

    df = merged[merged["_merge"] == "both"].drop(columns="_merge").dropna(subset=["Painrating"]).copy()
    for c in ("task", "experiment"):
        df[c] = df[c].astype(str)
    df["subj"] = df["task"] + "_" + df["ID"].astype(str)
    print(df.groupby("task")["Painrating"].describe().round(2))
    lo = df["task"].map({t: v[0] for t, v in C.RATING_SCALE.items()})
    hi = df["task"].map({t: v[1] for t, v in C.RATING_SCALE.items()})
    bad = (df["Painrating"] < lo) | (df["Painrating"] > hi)
    if bad.any():
        raise ValueError(f"ratings outside configured scale:\n{df[bad].groupby('task')['Painrating'].agg(['min','max'])}")
    df["y"] = (df["Painrating"] - lo) / (hi - lo) * C.OUT_MAX
    df = df.reset_index(drop=True)

    chk = alignment_report(df)
    chk.to_csv(C.REPORTS / "alignment_check.csv"); print(chk.round(3))
    if not chk["ok"].all():
        print("WARNING: alignment check failed for", list(chk.index[~chk["ok"]]))
    df.to_parquet(cache)
    return df
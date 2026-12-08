"""Config loading, the CN/MCI cohort and the shared subject-grouped folds."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")

Split = tuple[np.ndarray, np.ndarray]


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the YAML config; relative paths resolve against the repository root."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("data_path", "dictionary_path", "output_root"):
        cfg[key] = REPO_ROOT / cfg[key]
    cfg["folds"] = {key: REPO_ROOT / value for key, value in cfg["folds"].items()}
    return cfg


@dataclass
class Cohort:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray          # integer subject codes (pd.factorize, file order)
    session_ids: np.ndarray
    subject_ids: np.ndarray
    feature_names: list[str]


def load_cohort(cfg: dict[str, Any]) -> Cohort:
    """CN/MCI rows in file order; ``used_in_analysis`` is deliberately not filtered."""
    c = cfg["cohort"]
    frame = pd.read_csv(cfg["data_path"])
    classes = [c["classes"]["CN"], c["classes"]["MCI"]]
    frame = frame[frame[c["group_col"]].isin(classes)].reset_index(drop=True)
    names = [col for col in frame.columns if col not in set(c["meta_cols"])]
    dictionary = pd.read_csv(cfg["dictionary_path"])["name"].astype(str).tolist()
    if len(names) != c["n_features"] or names != dictionary:
        raise ValueError("feature columns do not match the feature dictionary (count or order)")
    X = frame[names].to_numpy(dtype=np.float64)
    if np.isinf(X).any():
        raise ValueError("feature table contains infinite values")
    return Cohort(
        X=X,
        y=(frame[c["group_col"]].to_numpy() == c["classes"]["MCI"]).astype(np.int64),
        groups=pd.factorize(frame[c["subject_col"]])[0].astype(np.int64),
        session_ids=frame[c["session_col"]].astype(str).to_numpy(),
        subject_ids=frame[c["subject_col"]].astype(str).to_numpy(),
        feature_names=names,
    )


@dataclass
class Folds:
    """Outer (train, test) positions and, per outer fold, inner positions local to outer-train.

    All index arrays are sorted ascending; training-row order affects several estimators.
    """

    outer: list[Split]
    inner: list[list[Split]]

    @property
    def n_outer_folds(self) -> int:
        return len(self.outer)


def _check_disjoint(subject_ids: np.ndarray, train: np.ndarray, test: np.ndarray, label: str):
    if set(subject_ids[train]) & set(subject_ids[test]):
        raise ValueError(f"subject leakage in {label}")


def load_folds(cfg: dict[str, Any], session_ids: np.ndarray, subject_ids: np.ndarray) -> Folds:
    """Read the committed fold CSVs; rows of the outer file must follow cohort order."""
    outer_df = pd.read_csv(cfg["folds"]["outer"])
    inner_df = pd.read_csv(cfg["folds"]["inner"])
    if not np.array_equal(outer_df["session_id"].astype(str).to_numpy(), session_ids):
        raise ValueError("outer fold rows are not in cohort session order")
    outer_fold = outer_df["outer_fold"].to_numpy()
    position = {session: i for i, session in enumerate(session_ids)}
    outer, inner = [], []
    for k in range(outer_fold.max() + 1):
        train = np.flatnonzero(outer_fold != k)
        outer.append((train, np.flatnonzero(outer_fold == k)))
        _check_disjoint(subject_ids, *outer[k], f"outer fold {k}")
        local = {pos: i for i, pos in enumerate(train)}
        rows = inner_df[inner_df["outer_fold"] == k]
        splits = []
        for j in range(rows["inner_fold"].max() + 1):
            sessions = rows.loc[rows["inner_fold"] == j, "session_id"].astype(str)
            test = np.array(sorted(local[position[s]] for s in sessions), dtype=int)
            mask = np.ones(len(train), dtype=bool)
            mask[test] = False
            splits.append((np.flatnonzero(mask), test))
            _check_disjoint(subject_ids[train], *splits[j], f"inner fold {j} of outer fold {k}")
        inner.append(splits)
    return Folds(outer, inner)


def _splits(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> list[Split]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(np.sort(tr), np.sort(te)) for tr, te in splitter.split(np.zeros(len(y)), y, groups)]


def make_folds(y: np.ndarray, groups: np.ndarray, n_outer: int = 4, n_inner: int = 4,
               seed: int = 42) -> Folds:
    """The generator of the committed fold CSVs (also used for synthetic tests)."""
    outer = _splits(y, groups, n_outer, seed)
    return Folds(outer, [_splits(y[tr], groups[tr], n_inner, seed) for tr, _ in outer])

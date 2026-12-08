"""Tests for the real cohort, the feature guard and the committed folds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baseline.data import load_cohort, load_config, load_folds, make_folds


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def cohort(cfg):
    return load_cohort(cfg)


@pytest.fixture(scope="module")
def frame(cfg):
    raw = pd.read_csv(cfg["data_path"])
    return raw[raw["group_code"].isin([0, 1])].reset_index(drop=True)


def _with_frame(cfg, frame: pd.DataFrame, path) -> dict:
    frame.to_csv(path, index=False)
    return {**cfg, "data_path": path}


def test_real_cohort_counts_and_features(cfg, cohort, frame):
    dictionary = pd.read_csv(cfg["dictionary_path"])
    assert cohort.X.shape == (186, 125)  # 203 sessions, 17 AD sessions dropped
    assert cohort.X.dtype == np.float64
    assert np.isnan(cohort.X).sum() == 143
    assert (cohort.y == 0).sum() == 129 and (cohort.y == 1).sum() == 57
    assert len(np.unique(cohort.groups)) == 144
    assert cohort.groups.min() == 0 and cohort.groups.max() == 143
    assert len(set(cohort.session_ids)) == 186
    assert cohort.feature_names == dictionary["name"].tolist()
    # used_in_analysis is not filtered: the 7 flagged CN/MCI sessions stay in.
    assert (~frame["used_in_analysis"].astype(bool)).sum() == 7
    np.testing.assert_array_equal(cohort.session_ids, frame["session_id"].astype(str))


def test_wrong_feature_count_rejected(cfg, frame, tmp_path):
    bad = frame.drop(columns=[frame.columns[6]])
    with pytest.raises(ValueError, match="dictionary"):
        load_cohort(_with_frame(cfg, bad, tmp_path / "features.csv"))


def test_feature_order_mismatch_rejected(cfg, frame, tmp_path):
    columns = list(frame.columns)
    first = len(cfg["cohort"]["meta_cols"])
    columns[first], columns[first + 1] = columns[first + 1], columns[first]
    with pytest.raises(ValueError, match="dictionary"):
        load_cohort(_with_frame(cfg, frame.loc[:, columns], tmp_path / "features.csv"))


def test_infinite_feature_rejected(cfg, frame, tmp_path):
    bad = frame.copy()
    bad.iloc[0, 6] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        load_cohort(_with_frame(cfg, bad, tmp_path / "features.csv"))


def test_committed_folds_are_subject_disjoint_partitions(cfg, cohort):
    folds = load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    assert folds.n_outer_folds == 4
    n = len(cohort.y)
    tests = np.sort(np.concatenate([test for _, test in folds.outer]))
    np.testing.assert_array_equal(tests, np.arange(n))
    for k, (train, test) in enumerate(folds.outer):
        assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)
        assert not set(cohort.groups[train]) & set(cohort.groups[test])
        assert set(cohort.y[test]) == {0, 1}
        assert len(folds.inner[k]) == 4
        inner_tests = np.sort(np.concatenate([te for _, te in folds.inner[k]]))
        np.testing.assert_array_equal(inner_tests, np.arange(len(train)))
        groups = cohort.groups[train]
        for inner_train, inner_test in folds.inner[k]:
            assert np.all(np.diff(inner_train) > 0) and np.all(np.diff(inner_test) > 0)
            assert not set(groups[inner_train]) & set(groups[inner_test])
            assert set(cohort.y[train][inner_test]) == {0, 1}


def test_committed_folds_match_their_generator(cfg, cohort):
    loaded = load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    rebuilt = make_folds(cohort.y, cohort.groups, n_outer=4, n_inner=4, seed=42)
    for (a_tr, a_te), (b_tr, b_te) in zip(loaded.outer, rebuilt.outer, strict=True):
        np.testing.assert_array_equal(a_tr, b_tr)
        np.testing.assert_array_equal(a_te, b_te)
    for a_k, b_k in zip(loaded.inner, rebuilt.inner, strict=True):
        for (a_tr, a_te), (b_tr, b_te) in zip(a_k, b_k, strict=True):
            np.testing.assert_array_equal(a_tr, b_tr)
            np.testing.assert_array_equal(a_te, b_te)


def test_folds_reject_cohort_order_mismatch(cfg, cohort):
    with pytest.raises(ValueError, match="order"):
        load_folds(cfg, cohort.session_ids[::-1], cohort.subject_ids)


@pytest.mark.parametrize("level", ["outer", "inner"])
def test_folds_reject_subject_leakage(cfg, cohort, tmp_path, level):
    outer = pd.read_csv(cfg["folds"]["outer"])
    inner = pd.read_csv(cfg["folds"]["inner"])
    if level == "outer":
        # One session of a two-session subject moves to another outer fold.
        part = outer[outer["outer_fold"] == 0]
        counts = part["subject_id"].value_counts()
        index = part.index[part["subject_id"] == counts.index[counts >= 2][0]][0]
        outer.loc[index, "outer_fold"] = 1
    else:
        # A subject with two sessions in outer-train is split across two inner folds.
        part = inner[inner["outer_fold"] == 0]
        counts = part["subject_id"].value_counts()
        index = part.index[part["subject_id"] == counts.index[counts >= 2][0]][0]
        inner.loc[index, "inner_fold"] = (inner.loc[index, "inner_fold"] + 1) % 4
    outer.to_csv(tmp_path / "outer.csv", index=False)
    inner.to_csv(tmp_path / "inner.csv", index=False)
    leaky = {**cfg, "folds": {"outer": tmp_path / "outer.csv", "inner": tmp_path / "inner.csv"}}
    with pytest.raises(ValueError, match="subject leakage"):
        load_folds(leaky, cohort.session_ids, cohort.subject_ids)

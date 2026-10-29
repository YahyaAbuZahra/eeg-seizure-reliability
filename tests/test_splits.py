"""Subject-level splits: no leakage, full coverage, balanced seizures — on the real subject table."""

import pandas as pd
import pytest

from eegrel.data.splits import check_splits, make_splits

# Subject table measured by the audit on 2026-10-19 (chb21 merged into chb01).
REAL = {"chb01": (73.4, 11), "chb02": (35.3, 3), "chb03": (38.0, 7), "chb04": (156.1, 4), "chb05": (39.0, 5),
        "chb06": (66.7, 10), "chb07": (67.1, 3), "chb08": (20.0, 5), "chb09": (67.9, 4), "chb10": (50.0, 7),
        "chb11": (34.8, 3), "chb12": (23.7, 40), "chb13": (33.0, 12), "chb14": (26.0, 8), "chb15": (40.0, 20),
        "chb16": (19.0, 10), "chb17": (21.0, 3), "chb18": (35.6, 6), "chb19": (29.9, 3), "chb20": (27.6, 8),
        "chb22": (31.0, 3), "chb23": (26.6, 7), "chb24": (21.3, 16)}
TABLE = pd.DataFrame(REAL, index=["hours", "n_seizures"]).T.astype({"n_seizures": int})


@pytest.mark.parametrize("k", [3, 5, 23])
def test_no_leakage_and_full_coverage(k):
    s = make_splits(TABLE, k=k, seed=1)
    check_splits(s, list(TABLE.index))
    assert "chb21" not in TABLE.index               # merged upstream


def test_seizures_are_balanced_across_test_folds():
    s = make_splits(TABLE, k=5, seed=42)
    per_fold = [f["n_seizures"]["test"] for f in s["folds"]]
    assert sum(per_fold) == 198
    assert max(per_fold) == 40                       # chb12 cannot be split further
    others = sorted(per_fold)[:-1]
    assert max(others) - min(others) <= 6


def test_validation_has_enough_subjects_and_is_not_dominated():
    for f in make_splits(TABLE, k=5, seed=42)["folds"]:
        assert len(f["val"]) >= 4
        assert f["n_seizures"]["val"] >= 15
        assert "chb12" not in f["val"]               # 40 seizures would overshoot the target


def test_deterministic():
    assert make_splits(TABLE, 5, 42) == make_splits(TABLE, 5, 42)

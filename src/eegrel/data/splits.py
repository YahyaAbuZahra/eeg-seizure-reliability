"""Subject-level cross-validation splits (step 06).

Rules enforced here (and tested):
  * the unit of splitting is the SUBJECT (chb21 already mapped to chb01),
    so no person ever appears in two of train / val / test;
  * every subject is in the test set exactly once across the K folds;
  * folds are balanced in number of seizures (greedy, largest first),
    because seizures are very unevenly distributed (chb12 alone has 40);
  * validation subjects come from a different fold than the test subjects,
    so model selection never sees the test subjects either.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def subject_table(recordings: pd.DataFrame, seizures: pd.DataFrame) -> pd.DataFrame:
    hours = recordings.groupby("subject")["duration_s"].sum().div(3600).rename("hours")
    n_sz = seizures.groupby("subject").size().rename("n_seizures")
    return hours.to_frame().join(n_sz).fillna({"n_seizures": 0}).astype({"n_seizures": int})


def balanced_folds(table: pd.DataFrame, k: int, seed: int) -> list[list[str]]:
    """Greedy: subjects sorted by seizures (desc, random tie-break) go to the fold
    with the fewest seizures so far (tie-break: fewest subjects, then fewest hours)."""
    rng = np.random.default_rng(seed)
    t = table.assign(_r=rng.random(len(table))).sort_values(["n_seizures", "_r"], ascending=[False, True])
    folds: list[list[str]] = [[] for _ in range(k)]
    load = np.zeros((k, 3))                            # seizures, subjects, hours
    for subj, row in t.iterrows():
        i = int(np.lexsort((load[:, 2], load[:, 1], load[:, 0]))[0])
        folds[i].append(subj)
        load[i] += (row.n_seizures, 1, row.hours)
    return [sorted(f) for f in folds]


def choose_validation(table: pd.DataFrame, pool: list[str], k: int, rng: np.random.Generator,
                      min_subjects: int = 4) -> list[str]:
    """Pick validation subjects from the non-test pool: about 1/(k-1) of the pool's seizures,
    at least `min_subjects` people, never letting one extreme subject dominate."""
    target = table.loc[pool, "n_seizures"].sum() / (k - 1)
    order = [pool[i] for i in rng.permutation(len(pool))]
    val, n = [], 0
    for s in order:
        if n >= 0.8 * target and len(val) >= min_subjects:
            break
        if n + table.loc[s, "n_seizures"] <= 1.25 * target:
            val.append(s)
            n += table.loc[s, "n_seizures"]
    for s in order:                                   # safety net for tiny pools
        if len(val) >= min_subjects:
            break
        if s not in val:
            val.append(s)
    return sorted(val)


def make_splits(table: pd.DataFrame, k: int = 5, seed: int = 42, min_val_subjects: int = 4) -> dict:
    folds = balanced_folds(table, k, seed)
    rng = np.random.default_rng(seed + 1)
    out = []
    for i in range(k):
        test = folds[i]
        pool = sorted(s for j, f in enumerate(folds) if j != i for s in f)
        val = choose_validation(table, pool, k, rng, min_val_subjects)
        train = sorted(set(pool) - set(val))
        out.append({"fold": i, "train": train, "val": val, "test": test,
                    "n_seizures": {part: int(table.loc[subs, "n_seizures"].sum())
                                   for part, subs in (("train", train), ("val", val), ("test", test))}})
    return {"strategy": "subject-level K-fold (seizure-balanced test folds); "
                        f"validation = >= {min_val_subjects} subjects drawn from the non-test pool",
            "k": k, "seed": seed, "folds": out}


def check_splits(splits: dict, all_subjects: list[str]) -> None:
    tested = []
    for f in splits["folds"]:
        parts = [set(f["train"]), set(f["val"]), set(f["test"])]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), f"overlap in fold {f}"
        assert parts[0] | parts[1] | parts[2] == set(all_subjects), f"fold {f['fold']} misses subjects"
        tested += f["test"]
    assert sorted(tested) == sorted(all_subjects), "each subject must be tested exactly once"


def save_splits(splits: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2))

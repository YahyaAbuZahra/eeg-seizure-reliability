"""Check every manuscript number against the returned packages (docs/manuscript/number_sources.csv).

python scripts/check_numbers.py --root-v1 <paper-v1> --root-v11 <paper-v1.1>
    --root-v12 <paper-v1.2 (E1)> --root-v13 <paper-v1.3 (G1)>
Table 3 (F4-within) is also checked cell by cell. Exits 1 on any mismatch.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLE3 = {  # model -> {(metric, condition): value in the manuscript}
    "cnn1d": {
        "shuffle": -0.182,
        "band_stop[band=delta]": -0.121,
        "band_stop[band=theta]": -0.032,
        "band_stop[band=alpha]": -0.004,
        "S:shuffle": -0.333,
    },
    "cnn1d_aug": {
        "shuffle": -0.088,
        "band_stop[band=delta]": -0.079,
        "band_stop[band=theta]": -0.021,
        "S:shuffle": -0.238,
        "S:band_stop[band=theta]": -0.200,
    },
    "cnn1d_aug_mo": {
        "shuffle": -0.116,
        "band_stop[band=delta]": -0.055,
        "band_stop[band=theta]": -0.024,
        "gaussian[snr_db=0]": -0.017,
        "S:shuffle": -0.190,
    },
    "eegnet": {"shuffle": -0.058, "band_stop[band=beta]": -0.011, "S:band_stop[band=delta]": -0.238},
    "ctx_cnn_4s": {
        "shuffle": -0.036,
        "band_stop[band=delta]": -0.080,
        "band_stop[band=theta]": -0.045,
        "band_stop[band=alpha]": -0.008,
    },
    "ctx_cnn": {
        "band_stop[band=delta]": -0.089,
        "band_stop[band=theta]": -0.037,
        "band_stop[band=alpha]": -0.005,
        "band_stop[band=gamma]": 0.006,
    },
    "ctxtf_4s": {
        "shuffle": -0.055,
        "band_stop[band=delta]": -0.095,
        "band_stop[band=theta]": -0.049,
        "band_stop[band=gamma]": 0.003,
        "gaussian[snr_db=0]": -0.009,
    },
    "ctxtf_16s": {"shuffle": -0.053, "band_stop[band=delta]": -0.106, "band_stop[band=theta]": -0.028},
    "ctxtf_30s": {
        "shuffle": -0.043,
        "band_stop[band=delta]": -0.090,
        "band_stop[band=theta]": -0.025,
        "gaussian[snr_db=0]": -0.012,
    },
    "ctxtf_aug": {"band_stop[band=delta]": -0.061, "band_stop[band=theta]": -0.014},
    "ctxtf_causal": {"shuffle": -0.030, "band_stop[band=theta]": -0.019},
    "ctxtf_4s_causal": {"shuffle": -0.028, "band_stop[band=delta]": -0.070, "band_stop[band=theta]": -0.030},
}


def value(root: Path, file: str, selector: str, column: str) -> float:
    p = root / file
    if selector.startswith("json:"):
        import json

        v = json.loads(p.read_text())
        for k in selector[5:].split("."):
            v = v[int(k)] if isinstance(v, list) else v[k]
        return v
    if selector == "count_rows":
        return len(pd.read_csv(p))
    d = pd.read_csv(p)
    if selector == "sum":
        return d[column].sum()
    if selector.startswith("row:"):
        return d.iloc[int(selector[4:])][column]
    if selector == "all":
        selector = ""
    for cond in filter(None, selector.split("&")):
        k, v = cond.split("=", 1)
        d = d[d[k].astype(str) == v]
    if not isinstance(column, str) or not column:
        raise ValueError(f"no column for {selector} in {file}")
    col, _, agg = column.partition(":")
    if agg:
        return getattr(d[col], agg)()
    if len(d) != 1:
        raise ValueError(f"{selector} selects {len(d)} rows in {file}")
    return d[col].iloc[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-v1", type=Path, required=True)
    ap.add_argument("--root-v11", type=Path, required=True)
    ap.add_argument("--root-v12", type=Path, required=True)
    ap.add_argument("--root-v13", type=Path, required=True)
    a = ap.parse_args()
    roots = {
        "paper-v1": a.root_v1,
        "paper-v1.1": a.root_v11,
        "paper-v1.2": a.root_v12,
        "paper-v1.3": a.root_v13,
        "repo": HERE,
    }
    bad = 0
    m = pd.read_csv(HERE / "docs/manuscript/number_sources.csv", dtype={"expected": str})
    for r in m.itertuples():
        got = float(value(roots[r.tag], r.file, r.selector, r.column if isinstance(r.column, str) else ""))
        exp = float(r.expected)
        dec = int(r.decimals)
        ok = abs(round(got, dec) - exp) < 10 ** -(dec + 3)
        bad += not ok
        print(
            f"{'ok ' if ok else 'BAD'} {r.marker:4} {r.text_value:32} text {r.expected:>9}  table {got:.6g}"
        )
    claims = pd.read_csv(roots["paper-v1.1"] / "results/revision/addendum/tables/d1_claims.csv")
    f4 = claims[claims.family == "F4-within"]
    seen = 0
    for model, cells in TABLE3.items():
        for key, v in cells.items():
            metric = "d_sensitivity" if key.startswith("S:") else "d_auroc"
            cond = key.removeprefix("S:")
            row = f4[(f4.id == model) & (f4.condition == cond) & (f4.metric == metric)]
            ok = len(row) == 1 and round(row.median_diff.iloc[0], 3) == v
            bad += not ok
            seen += 1
            if not ok:
                print(f"BAD Table 3 {model} {key}: text {v}, table {row.median_diff.tolist()}")
    ok = seen == len(f4)
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} Table 3: {seen} cells checked, {len(f4)} F4-within claims in the table")
    print("ALL NUMBERS MATCH" if not bad else f"{bad} MISMATCHES")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

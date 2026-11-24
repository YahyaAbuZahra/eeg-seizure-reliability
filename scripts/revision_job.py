#!/usr/bin/env python
"""One step of the revision pipeline (called by scripts/revision_pipeline.py; can be run by hand).

    python scripts/revision_job.py thresholds
    python scripts/revision_job.py stress --model ctxtf_aug --seed 43 --fold 2 --dataset siena --gpu 5

GPU steps take --gpu <physical index>; the process then sees only that GPU (pin_gpu).
Exit codes: 0 ok, 1 error, 10 gate b (grid), 11 gate c (outputs), 12 gates e/f (Siena), 13 gate g (disk),
15 gate h (frozen outputs changed), 16 gate i (legacy reproduction).
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.revision import jobs  # noqa: E402
from eegrel.revision.grids import GridBoundaryError  # noqa: E402
from eegrel.revision.pipeline import DiskSpaceError  # noqa: E402
from eegrel.revision.siena import SienaGateError  # noqa: E402

ADDENDUM = {
    "verify-frozen": "job_verify_frozen",
    "legacy-repro": "job_legacy_repro",
    "replicate-score": "job_replicate_score",
    "claim-checks": "job_claim_checks",
    "near-seizure-auprc": "job_near_seizure_auprc",
    "f5-sensitivity": "job_f5_sensitivity",
    "training-curves": "job_training_curves",
    "addendum-report": "job_addendum_report",
    "addendum-package": "job_addendum_package",
    "e1": "job_e1",
    "e1-package": "job_e1_package",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rescore-legacy", "thresholds", "gate-d", "siena-preprocess", "f5", "analysis", "package"):
        sub.add_parser(name)
    p = sub.add_parser("rescore")
    p.add_argument("--run", required=True)
    p = sub.add_parser("causal-cache")
    p.add_argument("--dataset", choices=["chb", "siena"], required=True)
    for name in ("siena-predict", "stress"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--fold", type=int, required=True)
        p.add_argument("--gpu", required=True)
        if name == "stress":
            p.add_argument("--dataset", choices=["chb", "siena"], required=True)
    p = sub.add_parser("siena-rescore")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("g1-rescore")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    sub.add_parser("g1-tables")
    sub.add_parser("g1-package")
    p = sub.add_parser("explain")
    p.add_argument("--run", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--gpu", required=True)
    p = sub.add_parser("tuar")
    p.add_argument("--gpu", required=True)
    # post-run addendum D1-D7 (prereg v1.3 §11a)
    for name in (
        "verify-frozen",
        "claim-checks",
        "near-seizure-auprc",
        "f5-sensitivity",
        "training-curves",
        "addendum-report",
        "addendum-package",
        "e1",
        "e1-package",
    ):
        sub.add_parser(name)
    p = sub.add_parser("legacy-repro")
    p.add_argument("--model", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--gpu", required=True)
    p = sub.add_parser("replicate-score")
    p.add_argument("--model", required=True)
    p.add_argument("--rep", type=int, required=True)
    a = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    log = logging.getLogger("revision")
    try:
        if a.cmd == "rescore-legacy":
            jobs.job_rescore_legacy(log)
        elif a.cmd == "thresholds":
            jobs.job_thresholds(log)
        elif a.cmd == "rescore":
            jobs.job_rescore(a.run, log)
        elif a.cmd == "gate-d":
            jobs.job_gate_d(log)
        elif a.cmd == "causal-cache":
            jobs.job_causal_cache(a.dataset, log)
        elif a.cmd == "siena-preprocess":
            jobs.job_siena_preprocess(log)
        elif a.cmd == "siena-predict":
            jobs.job_siena_predict(a.model, a.seed, a.fold, a.gpu, log)
        elif a.cmd == "siena-rescore":
            jobs.job_siena_rescore(a.model, a.seed, log)
        elif a.cmd in ("g1-rescore", "g1-tables", "g1-package"):
            from eegrel.revision import g1

            if a.cmd == "g1-rescore":
                g1.job_g1_rescore(a.model, a.seed, log)
            else:
                getattr(g1, {"g1-tables": "job_g1_tables", "g1-package": "job_g1_package"}[a.cmd])(log)
        elif a.cmd == "stress":
            jobs.job_stress(a.model, a.seed, a.fold, a.gpu, a.dataset, log)
        elif a.cmd == "explain":
            jobs.job_explain(a.run, a.fold, a.gpu, log)
        elif a.cmd == "f5":
            jobs.job_f5(log)
        elif a.cmd == "tuar":
            import os

            from eegrel.revision.tuar import run_tuar

            run_tuar(Path(os.environ["TUAR_DIR"]), a.gpu, jobs.REV / "tuar", log)
        elif a.cmd == "analysis":
            from eegrel.revision.analysis import run_analysis

            run_analysis(log)
        elif a.cmd == "package":
            from eegrel.revision.package import job_package

            job_package(log)
        elif a.cmd in ADDENDUM:
            from eegrel.revision import addendum as ad

            if a.cmd == "legacy-repro":
                ad.job_legacy_repro(a.model, a.fold, a.gpu, log)
            elif a.cmd == "replicate-score":
                ad.job_replicate_score(a.model, a.rep, log)
            else:
                getattr(ad, ADDENDUM[a.cmd])(log)
    except GridBoundaryError as exc:
        log.error("GridBoundaryError (gate b): %s", exc)
        return 10
    except jobs.MissingOutputError as exc:
        log.error("MissingOutputError (gate c): %s", exc)
        return 11
    except SienaGateError as exc:
        log.error("SienaGateError: %s", exc)
        return 12
    except DiskSpaceError as exc:
        log.error("%s (gate g)", exc)
        return 13
    except Exception as exc:  # addendum gates h / i carry their own names in the message
        if type(exc).__name__ in ("FrozenOutputError", "ReproductionError"):
            log.error("%s: %s", type(exc).__name__, exc)
            return 15 if type(exc).__name__ == "FrozenOutputError" else 16
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

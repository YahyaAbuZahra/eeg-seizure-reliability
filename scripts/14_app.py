#!/usr/bin/env python
"""Step 14 — Start the interactive reliability lab (back end + front end).

On the lab server:
    python scripts/14_app.py --gpu 5            # GPU for live inference / explanations
    python scripts/14_app.py --gpu cpu          # no GPU needed (slower live inference)
On your laptop (second terminal), forward the port, then open http://localhost:8000
    ssh -N -L 8000:localhost:8000 inesc-g07
(VS Code Remote-SSH forwards the port automatically.)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import PROJECT_ROOT, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--train-config", default="configs/train.yaml", help="for preprocess tag + splits")
    ap.add_argument("--gpu", default="cpu", help="GPU index or 'cpu'")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only reachable through SSH forwarding")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-models", action="store_true", help="browse saved results only (no torch)")
    args = ap.parse_args()

    import uvicorn

    from eegrel.app.server import create_app
    from eegrel.app.service import LabService

    ds_cfg, tr_cfg = load_config(args.dataset_config), load_config(args.train_config)
    runner = None
    if not args.no_models:
        from eegrel.app.models import ModelRunner
        from eegrel.gpu import pin_gpu

        runner = ModelRunner(pin_gpu(args.gpu))  # only that GPU is visible to this process
    service = LabService(
        ds_cfg["paths"]["processed"] / tr_cfg["data"]["preprocess_tag"],
        ds_cfg["paths"]["results"],
        PROJECT_ROOT / tr_cfg["data"]["splits"],
        runner=runner,
    )
    print(f"runs found: {[r['name'] for r in service.runs()]}", flush=True)
    print(f"open http://localhost:{args.port} (after SSH port forwarding)", flush=True)
    uvicorn.run(create_app(service), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

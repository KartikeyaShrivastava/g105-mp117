"""One command for the whole pipeline:  python -m mp117.run_all"""
import json
import shutil
import sys

import pandas as pd

from .checks import run_all_checks
from .config import load_params, resolve
from .findings import write_findings
from .monitor import run_monitoring
from .predict import predict_holdout
from .train import train_v1


def main(fresh=False):
    params = load_params()
    if fresh:   # start MLflow from zero so run ids are yours and nothing is duplicated
        for p in ("mlflow.db", "mlruns", "mlartifacts"):
            target = resolve(p)
            shutil.rmtree(target, ignore_errors=True) if target.is_dir() else target.unlink(missing_ok=True)
    paths = params["paths"]
    train, later, holdout = (pd.read_csv(resolve(paths[k])) for k in ("train", "later", "holdout"))

    print("1) seven data checks")
    issues = run_all_checks(train, later, holdout, params)
    print(json.dumps(issues, indent=1, default=str))

    print("2) training v1 (MLflow)")
    v1 = train_v1(params)

    print("3) monitoring, v2 retrain, promotion rule")
    mon = run_monitoring(v1, params)
    print(json.dumps({k: v for k, v in mon.items()}, indent=1, default=str))

    print("4) holdout predictions")
    out = predict_holdout(params)
    print(out.shape)

    write_findings(params, issues, v1, mon)
    with open(resolve(paths["metrics"]), "w") as f:
        json.dump({"v1": {"best": v1["best"]["name"], "run_id": v1["best"]["run_id"],
                          "all": [{k: r[k] for k in ("name", "mae_cv", "run_id")} for r in v1["all"]]},
                   "monitoring": mon}, f, indent=2, default=str)
    print("findings.yaml written")


if __name__ == "__main__":
    main(fresh="--fresh" in sys.argv)

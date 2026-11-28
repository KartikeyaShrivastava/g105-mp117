"""Train v1 with MLflow tracking: several settings, register the best as version 1."""
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict

from .cleaning import clean
from .config import load_params, resolve, sha256_of
from .features import build_pipeline, feature_columns, make_estimator


def setup_mlflow(params):
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])


def load_clean_train(params):
    return clean(pd.read_csv(resolve(params["paths"]["train"])), params)


def train_v1(params=None):
    params = params or load_params()
    setup_mlflow(params)
    seed = params["seed"]
    target = params["columns"]["target"]
    feats = feature_columns(params)
    data_hash = sha256_of(resolve(params["paths"]["train"]))   # hash of the ORIGINAL file

    df = load_clean_train(params)
    X, y = df[feats], df[target]
    cv = KFold(params["cv_folds"], shuffle=True, random_state=seed)

    results = []
    for spec in params["candidates"]:
        with mlflow.start_run(run_name=f"v1_{spec['name']}") as run:
            mlflow.log_param("data_sha256", data_hash)
            mlflow.log_param("model_type", spec["type"])
            mlflow.log_params({f"hp_{k}": v for k, v in spec["params"].items()})
            mlflow.log_param("n_rows_clean", len(df))
            mlflow.set_tag("stage", "v1_training")

            pipe = build_pipeline(make_estimator(spec, seed), params)
            oof = cross_val_predict(pipe, X, y, cv=cv)
            mae_cv = float(mean_absolute_error(y, oof))
            pipe.fit(X, y)
            mae_train = float(mean_absolute_error(y, pipe.predict(X)))
            mlflow.log_metric("mae_cv", mae_cv)
            mlflow.log_metric("mae_train", mae_train)
            info = mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
            results.append({"name": spec["name"], "run_id": run.info.run_id,
                            "mae_cv": mae_cv, "model_uri": info.model_uri, "spec": spec})
            print(f"  {spec['name']:<20} mae_cv={mae_cv:.3f}  run={run.info.run_id}")

    best = min(results, key=lambda r: r["mae_cv"])
    name = params["mlflow"]["registered_model_name"]
    mv = mlflow.register_model(best["model_uri"], name)          # becomes version 1
    client = MlflowClient()
    client.set_registered_model_alias(name, "champion", mv.version)
    client.set_model_version_tag(name, mv.version, "role", "v1")
    print(f"v1 = {best['name']} (run {best['run_id']}) registered as version {mv.version}")
    return {"best": best, "version": int(mv.version), "all": results, "data_sha256": data_hash}


if __name__ == "__main__":
    train_v1()

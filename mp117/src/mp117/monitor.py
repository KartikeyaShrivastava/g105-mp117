"""Drift (PSI), per-group MAE, retrain v2 and the promotion rule."""
import json

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from .cleaning import clean, sort_by_date
from .config import load_params, resolve, sha256_of
from .features import build_pipeline, feature_columns, make_estimator
from .train import load_clean_train, setup_mlflow


def psi(expected, actual, bins=10, eps=1e-4):
    """Population Stability Index with `bins` quantile bins taken from `expected`."""
    expected = np.asarray(expected, float)
    actual = np.asarray(actual, float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(train, later, params):
    bins = params["monitoring"]["psi_bins"]
    return {c: psi(train[c], later[c], bins) for c in params["columns"]["numeric"]}


def mae_by_group(model, later, params):
    feats, target, grp = feature_columns(params), params["columns"]["target"], params["columns"]["group"]
    out = {}
    for g, part in later.groupby(grp):
        out[g] = float(mean_absolute_error(part[target], model.predict(part[feats])))
    return out


def run_monitoring(v1_info, params=None):
    params = params or load_params()
    setup_mlflow(params)
    name = params["mlflow"]["registered_model_name"]
    feats, target = feature_columns(params), params["columns"]["target"]
    seed = params["seed"]
    client = MlflowClient()

    train = load_clean_train(params)
    later = sort_by_date(clean(pd.read_csv(resolve(params["paths"]["later"])), params))

    v1 = mlflow.sklearn.load_model(f"models:/{name}/{v1_info['version']}")

    # 1) PSI per numeric column, cleaned train vs later
    psi_values = psi_table(train, later, params)
    most_drifted = max(psi_values, key=psi_values.get)

    # 2) v1 MAE per section on later.csv
    group_mae = mae_by_group(v1, later, params)
    worst_group = max(group_mae, key=group_mae.get)

    # 3) retrain v2 on train + first 70% of later, compare on the last 30%
    cut = int(len(later) * params["monitoring"]["retrain_fraction"])
    later_fit, later_check = later.iloc[:cut], later.iloc[cut:]
    mae_v1_check = float(mean_absolute_error(later_check[target], v1.predict(later_check[feats])))

    train_v2 = pd.concat([train, later_fit], ignore_index=True)
    data_hash = sha256_of(resolve(params["paths"]["train"]))

    # choose v2's settings on an inner split of the 70% (the last-30% check set is never used here)
    inner_cut = int(len(later_fit) * params["monitoring"]["inner_fit_fraction"])
    inner_fit = pd.concat([train, later_fit.iloc[:inner_cut]], ignore_index=True)
    inner_val = later_fit.iloc[inner_cut:]
    inner_scores = {}
    for cand in params["candidates"]:
        m = build_pipeline(make_estimator(cand, seed), params).fit(inner_fit[feats], inner_fit[target])
        inner_scores[cand["name"]] = float(mean_absolute_error(inner_val[target], m.predict(inner_val[feats])))
    best_name = min(inner_scores, key=inner_scores.get)
    spec = next(c for c in params["candidates"] if c["name"] == best_name)

    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_param("model_type", spec["type"])
        mlflow.log_param("chosen_candidate", best_name)
        mlflow.log_params({f"hp_{k}": v for k, v in spec["params"].items()})
        mlflow.log_param("n_rows_fit", len(train_v2))
        mlflow.set_tag("stage", "v2_retrain")
        for n, v in inner_scores.items():
            mlflow.log_metric(f"mae_inner_val_{n}", v)
        v2 = build_pipeline(make_estimator(spec, seed), params).fit(train_v2[feats], train_v2[target])
        mae_v2_check = float(mean_absolute_error(later_check[target], v2.predict(later_check[feats])))
        mlflow.log_metric("mae_check_v1", mae_v1_check)
        mlflow.log_metric("mae_check_v2", mae_v2_check)
        mlflow.log_metric("mae_later_v1", float(mean_absolute_error(later[target], v1.predict(later[feats]))))
        for c, v in psi_values.items():
            mlflow.log_metric(f"psi_{c}", v)
        for g, v in group_mae.items():
            mlflow.log_metric(f"mae_later_v1_{g.replace(' ', '_')}", v)
        info = mlflow.sklearn.log_model(v2, name="model", serialization_format="cloudpickle")
        v2_run_id = run.info.run_id
    mv2 = mlflow.register_model(info.model_uri, name)    # version 2
    client.set_model_version_tag(name, mv2.version, "role", "v2")

    # 4) promotion rule: v2 must be at least 8% better on the last 30%
    improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    promote = improvement >= params["monitoring"]["min_improvement"]
    champion_version = int(mv2.version) if promote else int(v1_info["version"])
    client.set_registered_model_alias(name, "champion", champion_version)

    # export whichever model is now @champion for the API
    champion = mlflow.sklearn.load_model(f"models:/{name}@champion")
    out = resolve(params["paths"]["champion_model"])
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, out)

    return {
        "psi": psi_values, "most_drifted_feature": most_drifted,
        "mae_by_group": group_mae, "worst_served_group": worst_group,
        "mae_v1_on_check": mae_v1_check, "mae_v2_on_check": mae_v2_check,
        "improvement": improvement, "decision": "promote" if promote else "keep",
        "champion_version": champion_version, "v2_run_id": v2_run_id,
        "n_fit": len(train_v2), "n_check": len(later_check),
        "v2_candidate": best_name, "inner_scores": inner_scores,
    }

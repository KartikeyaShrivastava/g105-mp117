"""Predict the holdout file with the @champion model."""
import mlflow
import mlflow.sklearn
import pandas as pd

from .cleaning import clean
from .config import load_params, resolve
from .features import feature_columns


def predict_holdout(params=None):
    params = params or load_params()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    model = mlflow.sklearn.load_model(f"models:/{params['mlflow']['registered_model_name']}@champion")
    raw = pd.read_csv(resolve(params["paths"]["holdout"]))
    df = clean(raw, params, drop_duplicates=False)          # keep every record_id
    preds = model.predict(df[feature_columns(params)])
    out = pd.DataFrame({"record_id": raw["record_id"], "prediction": preds.round(3)})
    path = resolve(params["paths"]["predictions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out

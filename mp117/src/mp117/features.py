"""Model pipeline built only from standard scikit-learn parts (so joblib loads anywhere)."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_estimator(spec, seed):
    kind, p = spec["type"], dict(spec["params"])
    if kind == "ridge":
        return Ridge(**p)
    if kind == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **p)
    if kind == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed, **p)
    raise ValueError(f"unknown model type {kind}")


def build_pipeline(estimator, params):
    num = params["columns"]["numeric"]
    cat = params["columns"]["categorical"]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("pre", pre), ("model", estimator)])


def feature_columns(params):
    return params["columns"]["numeric"] + params["columns"]["categorical"]

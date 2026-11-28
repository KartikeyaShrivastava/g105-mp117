"""Write every value into findings.yaml (keeps all keys)."""
import yaml

from .config import resolve


def write_findings(params, data_issues, v1_info, mon):
    path = resolve(params["paths"]["findings"])
    form = yaml.safe_load(open(path))
    form["group_id"] = params["ids"]["group_id"]
    form["problem_id"] = params["ids"]["problem_id"]

    for kind, vals in data_issues.items():
        form["data_issues"][kind].update(vals)

    form["tracking"].update({
        "experiment_name": params["mlflow"]["experiment_name"],
        "best_run_id": v1_info["best"]["run_id"],
        "registered_model_name": params["mlflow"]["registered_model_name"],
        "champion_version": mon["champion_version"],
    })
    m = form["monitoring"]
    m["psi"] = {k: round(v, 4) for k, v in mon["psi"].items()}
    m["most_drifted_feature"] = mon["most_drifted_feature"]
    m["mae_by_group"] = {k: round(v, 4) for k, v in mon["mae_by_group"].items()}
    m["worst_served_group"] = mon["worst_served_group"]
    m["mae_v1_on_check"] = round(mon["mae_v1_on_check"], 4)
    m["mae_v2_on_check"] = round(mon["mae_v2_on_check"], 4)
    m["decision"] = mon["decision"]

    with open(path, "w") as f:
        f.write("# MP117 findings (written by src/mp117/findings.py from our own code)\n")
        yaml.safe_dump(form, f, sort_keys=False, default_flow_style=False)
    return form

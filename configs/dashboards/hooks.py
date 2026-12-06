"""This project's hooks for wandb-ablation-dashboard, named by `hooks:` in _project.yaml.

The dashboard calls them for every run it pulls; a run is {"curves": {metric: array},
"config": {run-config key: value}, ...}, with each curve under the name the spec uses.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

# metrics.classify_regime reads the sharpness eta * lambda_max(P^1/2 H_t P^1/2) as this logged
# curve times the run's lr_absolute.
SHARPNESS, FACTOR = "geometry/hessian_max_eigval", "lr_absolute"

# Pulled for every run, whatever its panels: regime() reads them.
METRICS = ("loss", SHARPNESS)


def regime(run):
    """monotonic | progressive sharpening | catapult | edge of stability | diverged, from the
    loss and the preconditioned sharpness (src/metrics.py), or None without a loss curve. Runs
    logged before the curve was preconditioned are classified from the loss alone unless P = 1
    (standard parameterization)."""
    from metrics import classify_regime        # imports JAX, so only once runs are pulled

    curves, config = run["curves"], run["config"]
    if "loss" not in curves:
        return None
    preconditioned = (config.get("sharpness_preconditioned")
                      or config.get("model.parameterization", "standard") == "standard")
    sharpness = (curves[SHARPNESS] * config[FACTOR] if preconditioned and SHARPNESS in curves
                 and config.get(FACTOR) is not None else None)
    return classify_regime(curves["loss"], sharpness)


def format_value(key, value):
    """target.terms as the sum of Hermite products it stands for, e.g. h1 + h1·h1."""
    if key == "target.terms" and value:
        return " + ".join("·".join(f"h{degree}" for degree in term.values()) for term in value)
    return value

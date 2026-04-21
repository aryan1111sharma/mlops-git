"""MLflow inference config experiment sweeper.

Runs multiple variants of inference_config.yaml signal thresholds against
a fixed historical dataset, logging each variant as a separate MLflow run
under the 'sentrade-inference' experiment.

Usage:
    python mlflow_experiments.py

Each run logs:
    Params:  all signal_thresholds and buzz_formula values
    Metrics: buy_count, sell_count, watch_count, hold_count, avg_confidence_score
    Artifact: the inference_config.yaml snapshot used
"""
from pathlib import Path

import yaml

EXPERIMENT_NAME = "sentrade-inference"
_INFERENCE_CONFIG_PATH = Path("config/inference_config.yaml")


def load_base_config():
    with open(_INFERENCE_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def run_experiment(cfg_variant: dict, run_name: str):
    """Log one inference config variant as an MLflow run.

    Args:
        cfg_variant: full inference config dict (modified thresholds).
        run_name:    human-readable label for this run.
    """
    raise NotImplementedError("MLflow experiment sweep not yet implemented.")


if __name__ == "__main__":
    raise NotImplementedError("Experiment sweep runner not yet implemented.")

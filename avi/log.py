import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


def add_metric_wandb(metrics: list, key: str, value: float, step: int):
    metrics.append({"key": str(key), "value": float(value), "step": int(step)})
    return 0


def log_all_metrics_wandb(run, metrics: list):
    if run is None:
        logger.debug("Provided W&B run is None. Skipping metrics logging.")
        return

    if not metrics:
        return

    grouped_by_step = defaultdict(dict)
    for m in metrics:
        grouped_by_step[m["step"]][m["key"]] = m["value"]

    sorted_steps = sorted(grouped_by_step.keys())

    for step in sorted_steps:
        step_data = grouped_by_step[step]
        run.log(step_data, step=step)


def log_params_safely_wandb(run, params: dict):
    if run is None:
        logger.debug("Provided W&B run is None. Skipping parameter logging.")
        return

    # Access the config directly from the passed run object
    current_config = run.config
    unique_params = {}

    for k, v in params.items():
        if k not in current_config:
            unique_params[k] = v
        elif current_config[k] != v:
            logger.warning(
                f"Warning: Param '{k}' already exists with value '{current_config[k]}'. Skipping new value '{v}'."
            )

    # Update the run's config locally
    if unique_params:
        run.config.update(unique_params)

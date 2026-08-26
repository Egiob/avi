"""Run the configured evaluation suite on an Equinox checkpoint."""

import json
import logging
import shutil
import tomllib
from pathlib import Path

import click
import equinox as eqx
import jax
from omegaconf import OmegaConf

from avi.environments.factory import create_environment
from avi.evaluation.factory import create_evaluator
from avi.evaluation.matches import custom_eval
from avi.evaluation.openings import generate_go_openings, generate_othello_openings, load_c4_openings, load_hex_openings
from avi.minizero.checkpoint import load_checkpoint
from avi.networks.factory import create_network
from avi.paths import CONFIG_ROOT, resolve_repo_path
from avi.policies import create_policy, get_alphazero_puct_cross_inference_policy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _load_config(config_path: Path):
    with config_path.open("rb") as config_file:
        config = OmegaConf.create(tomllib.load(config_file))
    OmegaConf.set_struct(config, True)
    return OmegaConf.to_container(config, resolve=True)


def _load_network(config, checkpoint_path, seed):
    net, net_state = create_network(config, seed)
    loaded = eqx.tree_deserialise_leaves(checkpoint_path, {"net": net, "state": net_state})
    net, net_state = loaded["net"], loaded["state"]
    if config["eval"]["avg_sym"]:
        net = eqx.tree_at(lambda model: model.equivariant, net, True)
    return eqx.nn.inference_mode(net), net_state


def _opening_states(env, env_name):
    if env_name == "c4":
        states, sequences, _ = load_c4_openings(env)
        return states, sequences
    if env_name == "hex":
        states, sequences, _ = load_hex_openings(env)
        return states, sequences
    if env_name == "go9x9":
        return generate_go_openings(env), None
    if env_name == "othello":
        return generate_othello_openings(env), None
    raise ValueError(f"Head-to-head evaluation is not supported for {env_name}")


def _load_opponent(env, config, checkpoint_path, seed):
    opponent = config["opponent"]
    if opponent["net"]["arch"].lower() == "minizero":
        opponent_net, opponent_state = load_checkpoint(checkpoint_path, config["env"]["name"])
    else:
        opponent_config = {**config, "net": opponent["net"], "inference": opponent["inference"]}
        opponent_net, opponent_state = _load_network(opponent_config, checkpoint_path, seed)

    inference = opponent["inference"]
    if inference["type"] == "cross":
        raise ValueError("The opponent must use a regular inference type; cross is reserved for the evaluated player")
    _, vmap_opponent_policy = create_policy(env, inference)
    return opponent_net, opponent_state, eqx.filter_jit(vmap_opponent_policy)


def _head_to_head(env, config, net, net_state, random_key, opponent_checkpoint, seed):
    env_name = config["env"]["name"].lower()
    states, sequences = _opening_states(env, env_name)
    opponent_net, opponent_state, vmap_opponent_policy = _load_opponent(env, config, opponent_checkpoint, seed)

    inference = config["inference"]
    if inference["type"] == "cross":
        _, vmap_policy = get_alphazero_puct_cross_inference_policy(
            env,
            n_sim=inference["n_simulations"],
            temperature=inference["temperature"],
            dirichlet_fraction=inference["dirichlet_fraction"],
            dirichlet_alpha=inference["dirichlet_alpha"],
            c_init=inference["c_init"],
        )
        evaluated_net = (opponent_net, net)
        evaluated_state = (opponent_state, net_state)
    else:
        _, vmap_policy = create_policy(env, inference)
        evaluated_net = net
        evaluated_state = net_state

    rewards = custom_eval(
        env,
        evaluated_net,
        evaluated_state,
        opponent_net,
        opponent_state,
        states,
        random_key,
        vmap_policy,
        vmap_opponent_policy,
    )
    return {
        "agent_score_first": float(rewards[0]),
        "agent_score_second": float(rewards[1]),
        "agent_score": float((rewards[0] + rewards[1]) / 2),
        "n_openings": len(sequences) if sequences is not None else int(states.terminated.shape[0]),
    }


@click.command()
@click.argument("config_name", type=str)
@click.argument("checkpoint_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--mode", type=click.Choice(["dataset", "oracle", "head-to-head"]), required=True)
@click.option(
    "--opponent-checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Opponent checkpoint for head-to-head evaluation.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory for evaluation metrics and evaluator artifacts.",
)
@click.option("--seed", type=int, default=None, help="Evaluation PRNG seed (defaults to the config seed).")
def main(config_name, checkpoint_path, mode, opponent_checkpoint, output_dir, seed):
    """Evaluate CHECKPOINT_PATH using config/eval/CONFIG_NAME.toml.

    Example: python evaluate.py sample ckpts/avi/c4/run/net_51200.eqx
    """
    config_name = config_name.removesuffix(".toml")
    config_path = CONFIG_ROOT / "eval" / f"{config_name}.toml"
    if not config_path.is_file():
        raise click.ClickException(f"Evaluation config not found: {config_path}")
    config = _load_config(config_path)
    seed = config["global"]["seed"] if seed is None else seed
    jax.config.update("jax_enable_x64", True)
    checkpoint_path = resolve_repo_path(checkpoint_path)
    output_dir = (
        output_dir
        or checkpoint_path.parent / "evaluation" / f"{checkpoint_path.stem}__{config_name}__{mode}__seed{seed}"
    )
    output_dir = resolve_repo_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = create_environment(config["env"])
    config["env"]["n_actions"] = env.n_actions
    net, net_state = _load_network(config, checkpoint_path, seed)

    random_key = jax.random.PRNGKey(seed)
    if mode == "head-to-head":
        if not opponent_checkpoint:
            raise click.ClickException("Head-to-head evaluation requires --opponent-checkpoint")
        opponent_checkpoint = resolve_repo_path(opponent_checkpoint)
        metrics = _head_to_head(
            env,
            config,
            net,
            net_state,
            random_key,
            opponent_checkpoint,
            seed,
        )
    else:
        policy, vmap_policy = create_policy(env, config["inference"])

    if mode == "dataset":
        evaluator = create_evaluator(env, policy, vmap_policy, config, str(output_dir))
        if not hasattr(evaluator, "run_prediction_eval"):
            raise click.ClickException(f"Dataset evaluation is not supported for {config['env']['name']}")
        result = evaluator.run_prediction_eval(random_key, net, net_state)
        metrics = {}
        for name, values in result.items():
            metrics[f"{name}_mae"] = float(values["mae"])
            metrics[f"{name}_mse"] = float(values["mse"])
            metrics[f"{name}_regret"] = float(values["regret"])
            values["df"].to_parquet(output_dir / f"{name}.parquet", compression="zstd")
    elif mode == "oracle":
        evaluator = create_evaluator(env, policy, vmap_policy, config, str(output_dir))
        if not hasattr(evaluator, "run_opening_eval"):
            raise click.ClickException(f"Oracle evaluation is not supported for {config['env']['name']}")
        if evaluator.opening_evaluator is None:
            raise click.ClickException("Oracle is unavailable; install the solver package for this environment")
        result = evaluator.run_opening_eval(random_key, net, net_state)
        if config["env"]["name"].lower() == "c4":
            dataframe, error_rate, blunder_rate = result
            metrics = {"error_rate": float(error_rate), "blunder_rate": float(blunder_rate)}
        else:
            dataframe, error_rate = result
            metrics = {"error_rate": float(error_rate)}
        dataframe.to_parquet(output_dir / "oracle.parquet", compression="zstd")
    elif mode != "head-to-head":
        raise AssertionError(f"Unsupported evaluation mode: {mode}")

    with (output_dir / "metrics.json").open("w") as metrics_file:
        json.dump({"mode": mode, **metrics}, metrics_file, indent=2)

    shutil.copyfile(config_path, output_dir / "config.toml")
    with (output_dir / "metadata.json").open("w") as metadata_file:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "config": str(config_path),
                "config_name": config_name,
                "mode": mode,
                "seed": seed,
                "opponent": config.get("opponent"),
            },
            metadata_file,
            indent=2,
        )

    logger.info("Evaluation metrics: %s", metrics)
    logger.info("Saved evaluation results to %s", output_dir)


if __name__ == "__main__":
    main()

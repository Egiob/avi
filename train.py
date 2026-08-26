import json
import logging
import os
import time
import tomllib

import click
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import tqdm
from omegaconf import OmegaConf

from avi.algorithms.factory import create_trainer
from avi.environments.factory import create_environment
from avi.evaluation.factory import create_evaluator
from avi.evaluation.matches import mcts_eval, random_eval
from avi.log import add_metric_wandb, log_all_metrics_wandb, log_params_safely_wandb
from avi.networks.factory import create_network
from avi.policies import create_policy
from avi.utils import get_num_params

try:
    import wandb

    WANDB_ENABLED = True
except ImportError:
    print("wandb not found, wandb logging will not work")
    WANDB_ENABLED = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@click.command()
@click.argument("alg_name", type=str)
@click.argument("config_name", type=str)
@click.argument("exp_name", type=str)
@click.option("--wandb", "use_wandb", flag_value=True, default=False)
@click.option("--config-path", type=click.Path(exists=True, dir_okay=False), default=None)
@click.argument("kwargs", nargs=-1, type=click.UNPROCESSED)
def main(alg_name: str, config_name: str, exp_name: str, use_wandb: bool, config_path, kwargs):
    if use_wandb and not WANDB_ENABLED:
        raise ImportError("wandb is not installed. Please install it to use wandb logging.")

    config_path = config_path or os.path.join("config", "train", alg_name, f"{config_name}.toml")
    with open(config_path, "rb") as f:
        toml_data = tomllib.load(f)

    base_cfg = OmegaConf.create(toml_data)
    OmegaConf.set_struct(base_cfg, True)
    cli_cfg = OmegaConf.from_dotlist(list(kwargs))

    p = OmegaConf.merge(base_cfg, cli_cfg)
    p = OmegaConf.to_container(p, resolve=True)

    host_name = os.uname().nodename

    run = None
    run_name = None
    run_id = p["global"]["run_id"] if p["global"]["run_id"] != "" else None
    resume = run_id is not None

    if use_wandb:
        run = wandb.init(project="avi", config=p, id=run_id, resume="allow")
        run_name = run.name
        run_id = run.id

    run_info = {
        "alg_name": alg_name,
        "env_name": p["env"]["name"].lower(),
        "exp_name": exp_name,
        "run_id": run_id,
        "iteration": 0,
        "total_grad_steps": 0,
    }

    device = jax.default_backend()

    seed = p["global"]["seed"]
    p["device"] = device
    p["run_name"] = run_name
    p["run_id"] = run_id
    p["host_name"] = host_name
    logger.info(p)

    env = create_environment(p["env"])

    p["env"]["n_actions"] = env.n_actions
    net, net_state = create_network(p, seed)

    if p["eval"].get("avg_sym", None):
        eval_net = eqx.tree_at(lambda x: x.equivariant, net, True)
    else:
        eval_net = net

    eval_net = eqx.nn.inference_mode(eval_net)
    n_params = get_num_params(net)[1]
    save_dir = f"ckpts/{alg_name}/{exp_name}/{run_id}"
    os.makedirs(save_dir, exist_ok=True)
    logger.info(f"Number of parameters: {n_params}")

    ### ALG INIT ###

    logger.info(f"Device: {device}")
    init_state = jax.jit(env.init)()
    random_key = jax.random.PRNGKey(seed)

    opt = optax.adam(p["train"]["lr"])
    opt_state = opt.init(eqx.filter(net, eqx.is_inexact_array))

    policy, vmap_policy = create_policy(env, p["inference"])

    vmap_policy_fn = eqx.filter_jit(vmap_policy)

    evaluator = None
    if p["eval"].get("train_eval", False):
        evaluator = create_evaluator(env, policy, vmap_policy, p, save_dir)

    trainer = create_trainer(alg_name, p, env, opt)

    buffer_state = trainer.init_buffer()

    if resume:
        last_ckpt_path = f"ckpts/{alg_name}/{exp_name}/{run_id}/net_last.eqx"
        last_buffer_path = f"ckpts/{alg_name}/{exp_name}/{run_id}/buffer_state_last.eqx"
        last_opt_state_path = f"ckpts/{alg_name}/{exp_name}/{run_id}/opt_state_last.eqx"
        last_rng_path = f"ckpts/{alg_name}/{exp_name}/{run_id}/rng_state.npy"
        run_info_path = f"ckpts/{alg_name}/{exp_name}/{run_id}/run_info.json"
        try:
            with open(run_info_path, "r") as f:
                run_info = json.load(f)
            net = eqx.tree_deserialise_leaves(last_ckpt_path, net)
            if isinstance(net, dict):
                net_state = net["state"]
                net = net["net"]
            opt_state = eqx.tree_deserialise_leaves(last_opt_state_path, opt_state)
            buffer_state = eqx.tree_deserialise_leaves(last_buffer_path, buffer_state)
            random_key = jnp.load(last_rng_path)
        except Exception:
            logger.exception("Failed loading. Starting new")

    log_params_safely_wandb(run, p)

    n_envs = p["train"]["n_envs"]

    n_train_steps = p["train"]["n_train_steps"]

    metrics = []

    init_states = jax.tree.map(lambda x: jnp.repeat(x[None, ...], n_envs, axis=0), init_state)

    states = init_states

    total_grad_steps = run_info["total_grad_steps"]
    start_iter = run_info["iteration"]

    for i in tqdm.trange(start_iter, p["global"]["n_iter"]):
        t0_iter = time.time()
        if i == 0:
            pass

        else:
            random_key, subkey = jax.random.split(random_key)

            states, net, net_state, opt_state, buffer_state, train_metrics = trainer.iter(
                subkey, states, net, net_state, opt_state, buffer_state
            )

            value_loss = train_metrics["value_loss"]
            policy_loss = train_metrics["policy_loss"]
            avg_episode_length = train_metrics["avg_episode_length"]
            td = time.time() - t0_iter
            total_grad_steps += n_train_steps
            gs_ps = n_train_steps / td

        if i % p["eval"]["play_every_n_iter"] == 0:
            logger.info(f"Iteration {i} eval:")
            random_key, subkey = jax.random.split(random_key)
            eval_net = eqx.combine(
                eqx.filter(net, eqx.is_inexact_array),
                eqx.filter(eval_net, lambda x: not eqx.is_inexact_array(x)),
            )
            eval_net_state = net_state

            if p["eval"].get("n_random_games", 0) > 0:
                t0_random = time.time()
                randomscore0, randomscore1 = random_eval(
                    env, eval_net, eval_net_state, p["eval"]["n_random_games"], subkey, vmap_policy_fn
                )
                rs0, rs1 = float(randomscore0), float(randomscore1)
                rs = (rs0 + rs1) / 2

                add_metric_wandb(metrics, "random_score0", rs0, total_grad_steps)
                add_metric_wandb(metrics, "random_score1", rs1, total_grad_steps)
                add_metric_wandb(metrics, "random_score", rs, total_grad_steps)

                logger.info(f"random_score: {rs:.4f} ({rs0:.4f}, {rs1:.4f})")
                logger.debug(f"random_eval_time: {time.time() - t0_random:.3f}s")

            if p["eval"].get("n_mcts_games", 0) > 0:
                t0_mcts = time.time()
                random_key, subkey = jax.random.split(random_key)
                mcts_score0, mcts_score1 = mcts_eval(
                    env,
                    eval_net,
                    eval_net_state,
                    p["eval"]["n_mcts_games"],
                    subkey,
                    vmap_policy_fn,
                    n_sim=p["eval"]["n_mcts_sim"],
                )
                mc0 = float(mcts_score0)
                mc1 = float(mcts_score1)
                mc = (mc0 + mc1) / 2

                add_metric_wandb(metrics, f"mcts_score0_{p['eval']['n_mcts_sim']}", mc0, total_grad_steps)
                add_metric_wandb(metrics, f"mcts_score1_{p['eval']['n_mcts_sim']}", mc1, total_grad_steps)
                add_metric_wandb(metrics, f"mcts_score_{p['eval']['n_mcts_sim']}", mc, total_grad_steps)

                logger.info(f"mcts_score: {mc:.4f} ({mc0:.4f}, {mc1:.4f})")
                logger.debug(f"mcts_eval_time: {time.time() - t0_mcts:.3f}s")

        train_eval_every = p["eval"].get("train_eval_every_n_iter", p["eval"]["play_every_n_iter"])
        if evaluator is not None and i % train_eval_every == 0:
            logger.info(f"Iteration {i} training evaluator:")
            random_key, subkey = jax.random.split(random_key)
            evaluator.total_grad_steps = total_grad_steps
            evaluator_metrics = evaluator.train_eval(eval_net, net_state, subkey)
            print(evaluator_metrics)

            for key, value in evaluator_metrics.items():
                add_metric_wandb(metrics, key, value, total_grad_steps)
                logger.info(f"{key}: {value:.4f}")

        if i % p["log"]["save_every_n_iter"] == 0:
            net_name = f"net_{total_grad_steps}.eqx"
            eqx.tree_serialise_leaves(os.path.join(save_dir, net_name), {"net": net, "state": net_state})
            eqx.tree_serialise_leaves(os.path.join(save_dir, "net_last.eqx"), {"net": net, "state": net_state})
            with open(os.path.join(save_dir, "params.json"), "w") as f:
                json.dump(p, f, indent=4)

            run_info = {
                "alg_name": alg_name,
                "env_name": p["env"]["name"].lower(),
                "exp_name": exp_name,
                "run_id": run_id,
                "iteration": i + 1,
                "total_grad_steps": total_grad_steps,
            }
            with open(os.path.join(save_dir, "run_info.json"), "w") as f:
                json.dump(run_info, f, indent=4)

            eqx.tree_serialise_leaves(os.path.join(save_dir, "opt_state_last.eqx"), opt_state)
            with open(os.path.join(save_dir, "rng_state.npy"), "wb") as f:
                jnp.save(f, random_key)
            try:
                eqx.tree_serialise_leaves(os.path.join(save_dir, "buffer_state_last.eqx"), buffer_state)
            except Exception as e:
                print(f"Failed to save buffer state: {e}")

        if i % p["log"]["log_every_n_iter"] == 0:
            if i > 0:
                add_metric_wandb(metrics, "value_loss", value_loss.mean(), total_grad_steps)
                add_metric_wandb(metrics, "policy_loss", policy_loss.mean(), total_grad_steps)
                add_metric_wandb(metrics, "grad_steps", total_grad_steps, total_grad_steps)
                add_metric_wandb(metrics, "grad_steps_per_sec", gs_ps, total_grad_steps)
                add_metric_wandb(metrics, "avg_episode_length", avg_episode_length, total_grad_steps)

            log_all_metrics_wandb(run, metrics)
            metrics = []

    net_name = f"net_{total_grad_steps}.eqx"
    eqx.tree_serialise_leaves(os.path.join(save_dir, net_name), {"net": net, "state": net_state})


if __name__ == "__main__":
    main()

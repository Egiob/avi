"""Smoke-test every public training configuration with training evaluation enabled."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _toy_config(algorithm, game):
    algorithm_config = (
        "n_simulations = 1\n\n[train.uct]\n"
        "temperature = 1.0\ndirichlet_alpha = 1.0\n"
        "dirichlet_fraction = 0.25\nc_init = 3.0\nc_base = 1\n"
        if algorithm == "az"
        else "greedy_epsilon = 0.3\n"
    )
    inference = (
        'type = "puct"\ntemperature = 0.2\ndirichlet_alpha = 1.0\n'
        "dirichlet_fraction = 0.05\nc_init = 3.0\nn_simulations = 1\n"
        if algorithm == "az"
        else 'type = "greedy"\n'
    )
    game_config = {
        "c4": 'name = "c4"\n',
        "hex": 'name = "hex"\nsize = 7\n',
        "go9x9": 'name = "go9x9"\nn_actions = 82\n',
        "othello": 'name = "othello"\n',
    }[game]
    minizero = ""
    if game in {"go9x9", "othello"}:
        checkpoint = f"models/minizero/{'go_9x9' if game == 'go9x9' else 'othello'}_az_n200.eqx"
        minizero = (
            "\n[eval.minizero]\n"
            f'checkpoint = "{checkpoint}"\n'
            "c_init = 1.25\ndirichlet_alpha = 0.3\n"
            "dirichlet_fraction = 0.25\nn_simulations = 1\ntemperature = 1.0\n"
        )
    return f'''[global]
alg_name = "{algorithm}"
seed = 0
n_iter = 2
run_id = ""

[env]
{game_config}gamma = 1.0

[train]
n_envs = 2
n_collect_steps = 2
lr = 3e-4
batch_size = 2
buffer_size = 16
n_train_steps = 1
sample_sym = false
{algorithm_config}
[eval]
n_random_games = 0
n_mcts_games = 0
n_mcts_sim = 1
play_vs_oracle = false
train_eval = true
play_every_n_iter = 1
train_eval_every_n_iter = 1
avg_sym = false
{minizero}
[inference]
{inference}
[log]
log_every_n_iter = 1
save_every_n_iter = 1
loss_subsample_rate = 1

[net]
arch = "dense"
activation = "gelu"
embed_dim = 16
out_tanh = false
equivariant = false
dtype = "float32"

[net.body]
depth = 1
width = 16
n_blocks = 1

[net.head]
depth = 1
width = 16
'''


@pytest.mark.parametrize(
    ("algorithm", "game"),
    [
        ("avi", "c4"),
        ("avi", "hex"),
        ("avi", "go9x9"),
        ("avi", "othello"),
        ("az", "c4"),
        ("az", "hex"),
    ],
)
def test_training_configuration_smoke(tmp_path, algorithm, game):
    """Exercise initialization, train_eval, one update, and checkpointing."""
    config_path = tmp_path / f"{algorithm}_{game}.toml"
    config_path.write_text(_toy_config(algorithm, game))
    experiment = f"pytest_train_smoke_{algorithm}_{game}"
    output_dir = REPO_ROOT / "ckpts" / algorithm / experiment
    command = [sys.executable, "train.py", algorithm, "toy", experiment, "--config-path", str(config_path)]
    environment = os.environ.copy()
    if game == "c4":
        environment["JAX_ENABLE_X64"] = "1"
    else:
        environment.pop("JAX_ENABLE_X64", None)

    try:
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert completed.returncode == 0, (
            f"Smoke test failed for {algorithm}/{game}.\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
        assert (output_dir / "None" / "net_last.eqx").is_file()
    finally:
        if output_dir.exists():
            shutil.rmtree(output_dir)

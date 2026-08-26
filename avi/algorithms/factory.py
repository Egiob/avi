"""Construction of the supported training algorithms."""

from avi.algorithms.avi import ViTrainer
from avi.algorithms.az import AzTrainer


def create_trainer(alg_name, config, env, optimizer):
    """Build a trainer from the normalized experiment configuration."""
    train = config["train"]

    if alg_name == "avi":
        return ViTrainer(
            n_envs=train["n_envs"],
            n_collect_steps=train["n_collect_steps"],
            greedy_epsilon=train["greedy_epsilon"],
            sample_sym=train["sample_sym"],
            batch_size=train["batch_size"],
            buffer_size=train["buffer_size"],
            n_train_steps=train["n_train_steps"],
            env=env,
            opt=optimizer,
        )

    if alg_name == "az":
        uct = train["uct"]
        return AzTrainer(
            n_envs=train["n_envs"],
            n_collect_steps=train["n_collect_steps"],
            n_simulations=train["n_simulations"],
            n_train_steps=train["n_train_steps"],
            batch_size=train["batch_size"],
            buffer_size=train["buffer_size"],
            opt=optimizer,
            env=env,
            pb_c_init=uct["c_init"],
            pb_c_base=uct["c_base"],
            dirichlet_alpha=uct["dirichlet_alpha"],
            dirichlet_fraction=uct["dirichlet_fraction"],
            temperature=uct["temperature"],
            sample_sym=train["sample_sym"],
        )

    raise ValueError(f"Unknown algorithm: {alg_name}")

"""Construction of the currently supported evaluators."""


def create_evaluator(env, policy, vmap_policy, config, save_dir):
    """Build an evaluator without exposing game-specific imports to train.py."""
    evaluation = config["eval"]
    env_name = config["env"]["name"].lower()
    minizero = {
        "checkpoint": None,
        "c_init": 1.25,
        "dirichlet_alpha": 0.3,
        "dirichlet_fraction": 0.25,
        "n_simulations": 200,
        "temperature": 1.0,
        **evaluation.get("minizero", {}),
    }

    if env_name == "c4":
        from avi.evaluation.c4 import C4Evaluator

        return C4Evaluator(
            env,
            policy=policy,
            vmap_policy=vmap_policy,
            save_dir=save_dir,
            play_vs_oracle=evaluation["play_vs_oracle"],
        )

    if env_name == "hex":
        from avi.evaluation.hex import HexEvaluator

        return HexEvaluator(
            env=env,
            policy=policy,
            vmap_policy=vmap_policy,
            save_dir=save_dir,
            play_vs_oracle=evaluation["play_vs_oracle"],
        )

    if env_name == "othello":
        from avi.evaluation.othello import OthelloEvaluator

        return OthelloEvaluator(
            env=env,
            policy=policy,
            vmap_policy=vmap_policy,
            save_dir=save_dir,
            minizero_c_init=minizero["c_init"],
            minizero_dirichlet_alpha=minizero["dirichlet_alpha"],
            minizero_dirichlet_fraction=minizero["dirichlet_fraction"],
            minizero_n_sim=minizero["n_simulations"],
            minizero_temperature=minizero["temperature"],
            minizero_checkpoint=minizero.get("checkpoint"),
        )

    if env_name == "go9x9":
        from avi.evaluation.go import GoEvaluator

        return GoEvaluator(
            env=env,
            policy=policy,
            vmap_policy=vmap_policy,
            save_dir=save_dir,
            minizero_c_init=minizero["c_init"],
            minizero_dirichlet_alpha=minizero["dirichlet_alpha"],
            minizero_dirichlet_fraction=minizero["dirichlet_fraction"],
            minizero_n_sim=minizero["n_simulations"],
            minizero_temperature=minizero["temperature"],
            minizero_checkpoint=minizero.get("checkpoint"),
        )

    raise ValueError(f"Unknown environment: {env_name}")


__all__ = ["create_evaluator"]
